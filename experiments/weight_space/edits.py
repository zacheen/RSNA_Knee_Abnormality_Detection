"""The hand-written weight edits of PROTOCOL.md, applied greedily and scored on dev-A, with dev-B only for edits dev-A accepts.

Every magnitude below was fixed before scoring.

Usage
  python experiments/weight_space/edits.py
"""
import json

import torch

from head import LABELS, WORK, head_logits, load_head, load_set, n_changed, score

SLOTS = ["FS sag", "FS cor", "FS ax", "nonFS sag", "nonFS cor"]
K = {lab: i for i, lab in enumerate(LABELS)}
STEP_GAIN = 300.0  # the smallest gap between slot projections is 0.033, so 300 * 0.0165 saturates tanh
BIAS = 1.0  # attention logit added to a favoured slot, about e times its weight before the softmax renormalizes


def layernorm_constant_direction(h):
    """LayerNorm output minus its bias has zero mean over dims, so its dot with 1/gamma is 0 for every token.

    A token's projection on this direction is therefore set by slot_emb and pos_emb alone, which makes it a slot id.
    """
    v = 1 / h["proj.1.weight"]
    return v / v.norm()


def slot_projection(h, v):
    """Each slot's projection on v at mid depth. Depth moves it by under 0.005, a sixth of the smallest slot gap."""
    return (h["proj.1.bias"] + h["slot_emb.weight"] + h["pos_emb.bias"]) @ v + 0.5 * (h["pos_emb.weight"][:, 0] @ v)


def free_units(h, n=4):
    """The hidden units of the attention MLP whose outgoing weights are smallest, zeroed in place so they can be repurposed.

    n must be len(SLOTS) - 1, one unit per gap between consecutive slots, or install_slot_steps fails.
    """
    units = h["score.3.weight"].norm(dim=0).argsort()[:n].tolist()
    h["score.3.weight"][:, units] = 0
    return units


def install_slot_steps(h, units):
    """Turn the freed units into tanh steps between consecutive slots on the slot-id direction, and return the slot order."""
    v = layernorm_constant_direction(h)
    x = slot_projection(h, v)
    order = x.argsort().tolist()
    for i, u in enumerate(units):
        h["score.0.weight"][u] = STEP_GAIN * v
        h["score.0.bias"][u] = -STEP_GAIN * (x[order[i]] + x[order[i + 1]]) / 2
    return order


def set_slot_bias(h, units, order, k, bias_by_slot):
    """Write a per-slot attention bias for finding k.

    Step i is -1 below its threshold and +1 above, so slots order[i] and order[i+1] differ by twice its weight.
    """
    b = [bias_by_slot.get(SLOTS[s], 0.0) for s in order]
    for i, u in enumerate(units):
        h["score.3.weight"][k, u] = (b[i + 1] - b[i]) / 2


FOCAL = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Contusion", "Fracture"]
DIFFUSE = ["Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis"]

# (name, hypothesis, edit), in the order they are tried. Edit is ("slot", findings, {slot: bias}),
# ("temp", findings, factor) with factor multiplying the attention logits so above 1 sharpens,
# or ("borrow", dst, src, coefficient) adding coefficient * cls_w[src] to cls_w[dst].
EDITS = [
    ("lateral_oa_coronal", "Lateral OA puts 43% of its attention on FS axial, but tibiofemoral joint space and osteophytes are read on coronal images.",
     ("slot", ["Lateral OA"], {"FS cor": BIAS, "nonFS cor": BIAS})),
    ("medial_oa_coronal", "The same reasoning for Medial OA, which also leans on FS axial (39%).",
     ("slot", ["Medial OA"], {"FS cor": BIAS, "nonFS cor": BIAS})),
    ("lateral_meniscus_sag_cor", "Meniscal tears are read on sagittal and coronal FS images, not axial, yet a third of Lateral Meniscus attention is axial.",
     ("slot", ["Lateral Meniscus"], {"FS sag": BIAS, "FS cor": BIAS})),
    ("mcl_coronal", "The MCL runs in the coronal plane, yet MCL attends to FS axial most (47%), and MCL is the weakest finding on dev-A.",
     ("slot", ["MCL"], {"FS cor": BIAS})),
    ("acl_sagittal", "The ACL is read on sagittal images, which get 32% of ACL attention.",
     ("slot", ["ACL"], {"FS sag": BIAS})),
    ("bone_nonfs", "Non-FS slots get under 9% of attention for every finding, although they show marrow and degenerative change, and dropping them hurt Lateral OA and Lateral Meniscus in V5A.",
     ("slot", ["Medial OA", "Lateral OA", "PF OA", "Fracture"], {"nonFS sag": BIAS, "nonFS cor": BIAS})),
    ("sharpen_focal", "Focal lesions sit on a few windows, so sharper attention should pick them out.",
     ("temp", FOCAL, 1.5)),
    ("smooth_diffuse", "Diffuse findings such as effusion and OA are spread over many windows, so flatter attention should average more evidence.",
     ("temp", DIFFUSE, 1 / 1.5)),
    ("fracture_from_contusion", "Fracture has the fewest positives (27 on dev-A), its output direction is closest to Contusion (cosine 0.49), and fractures usually come with marrow contusion.",
     ("borrow", "Fracture", "Contusion", 0.3)),
    ("mcl_from_contusion", "MCL is second closest to Contusion (cosine 0.45), and a valgus injury bruises bone while it tears the MCL.",
     ("borrow", "MCL", "Contusion", 0.3)),
]


def apply(h, units, order, spec, kept_bias):
    kind = spec[0]
    if kind == "slot":
        # a slot edit replaces the finding's whole bias row, so an earlier slot edit on the same finding is merged in
        merged = slot_bias_after(kept_bias, spec)
        for f in spec[1]:
            set_slot_bias(h, units, order, K[f], merged[f])
    elif kind == "temp":
        for f in spec[1]:
            # the freed units are left out, so a slot bias already written is not rescaled
            keep = [j for j in range(h["score.3.weight"].shape[1]) if j not in units]
            h["score.3.weight"][K[f], keep] *= spec[2]
            h["score.3.bias"][K[f]] *= spec[2]
    elif kind == "borrow":
        h["cls_w"][K[spec[1]]] += spec[3] * h["cls_w"][K[spec[2]]]


def slot_bias_after(state, spec):
    """The per-finding slot biases once spec is applied on top of state."""
    if spec[0] != "slot":
        return state
    out = {f: dict(b) for f, b in state.items()}
    for f in spec[1]:
        prev = out.get(f, {})
        out[f] = {**prev, **{s: prev.get(s, 0.0) + b for s, b in spec[2].items()}}
    return out


def clone(h):
    return {k: v.clone() for k, v in h.items()}


def main():
    sets = {n: load_set(n) for n in ("devA", "devB")}

    def run(h, name):
        f, p, y = sets[name]
        return score(y, head_logits(h, f, p), True)

    h0 = load_head()
    log = {"baseline": {"devA": run(h0, "devA")[0], "devB": run(h0, "devB")[0]}}
    cur = clone(h0)
    units = free_units(cur)
    order = install_slot_steps(cur, units)
    log["freed_units"] = units
    log["slot_order"] = [SLOTS[s] for s in order]
    log["after_freeing"] = {"devA": run(cur, "devA")[0], "devB": run(cur, "devB")[0]}
    best_a, best_b = log["after_freeing"]["devA"], log["after_freeing"]["devB"]
    kept_bias = {}
    log["edits"] = []
    for name, hyp, spec in EDITS:
        trial = clone(cur)
        apply(trial, units, order, spec, kept_bias)
        a, per_a = run(trial, "devA")
        per_cur = run(cur, "devA")[1]
        row = {"name": name, "hypothesis": hyp, "devA": a, "devA_delta": a - best_a,
               "devA_per_finding_delta": {k: per_a[k] - per_cur[k] for k in per_a}}
        row["kept"] = False
        if a - best_a >= 0.002:
            b, _ = run(trial, "devB")
            row["devB"], row["devB_delta"] = b, b - best_b
            row["kept"] = b >= best_b
        if row["kept"]:
            cur, best_a, best_b = trial, a, row["devB"]
            kept_bias = slot_bias_after(kept_bias, spec)
        log["edits"].append(row)
        top = max(row["devA_per_finding_delta"].items(), key=lambda kv: abs(kv[1]))
        print(f"{name:26s} dA={row['devA_delta']:+.4f} dB={row.get('devB_delta', float('nan')):+.4f} "
              f"kept={row['kept']} largest per-finding change {top[0]} {top[1]:+.3f}", flush=True)
    changed, total = n_changed(h0, cur)
    log["final"] = {"devA": best_a, "devB": best_b, "head_params_changed": changed, "head_params": total}
    torch.save(cur, WORK / "ws" / "edited_head.pt")
    (WORK / "ws" / "edits_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: log[k] for k in ("baseline", "after_freeing", "freed_units", "slot_order", "final")}, indent=1))


if __name__ == "__main__":
    main()
