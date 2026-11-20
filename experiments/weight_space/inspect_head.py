"""Print what the head's weights say per finding, and the baseline on dev-A and dev-B."""
import numpy as np
import torch
from head import LABELS, head_logits, load_head, load_set, score, windows

h = load_head()
for k, v in h.items():
    print(k, tuple(v.shape), f"norm={float(v.norm()):.3f}")
cw = h["cls_w"]
print("cls_w row norm", {l: round(float(n), 2) for l, n in zip(LABELS, cw.norm(dim=1))})
print("cls_b", {l: round(float(b), 2) for l, b in zip(LABELS, h["cls_b"])})
cos = torch.nn.functional.normalize(cw, dim=1) @ torch.nn.functional.normalize(cw, dim=1).T
print("cls_w cosine\n", np.round(cos.cpu().numpy(), 2))
s3 = h["score.3.weight"]
print("score last-layer row norm", {l: round(float(n), 2) for l, n in zip(LABELS, s3.norm(dim=1))})
print("score last-layer bias", {l: round(float(b), 2) for l, b in zip(LABELS, h["score.3.bias"])})
print("slot_emb norm", [round(float(n), 3) for n in h["slot_emb.weight"].norm(dim=1)], "pos_emb norm", round(float(h["pos_emb.weight"].norm()), 3))
f, p, y = load_set("devA")
out, a = head_logits(h, f, p, return_attn=True)
slot, centre = windows()
mass = torch.stack([a[:, slot == s].sum(1).mean(0) for s in range(5)], 1)  # [K, slot]
print("attention mass by slot (FS sag, FS cor, FS ax, nonFS sag, nonFS cor)")
for l, m in zip(LABELS, mass.cpu().numpy()):
    print(f"  {l:18s}", np.round(m, 2))
ent = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(1).mean(0)
print("attention entropy (max log90=4.50)", {l: round(float(e), 2) for l, e in zip(LABELS, ent)})
for name in ("devA", "devB"):
    f, p, y = load_set(name)
    m, per = score(y, head_logits(h, f, p), True)
    pos = {l: int(((y[:, j] >= 0.5)).sum()) for j, l in enumerate(LABELS)}
    print(name, round(m, 4), {k: round(v, 3) for k, v in per.items()}, "positives", pos)
