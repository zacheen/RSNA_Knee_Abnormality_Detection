"""WindowNet's head re-run on cached window features, plus the scoring rules of PROTOCOL.md.

head_logits must match WindowNet.forward in eval mode. check() compares the two on a few gold studies.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from config import LABELS, WORK  # noqa: E402
from model import load_checkpoint  # noqa: E402

CKPT = ROOT / "data/models/F0/kneenet_ep12.pt"
HEAD_KEYS = ("proj.", "slot_emb.", "pos_emb.", "score.", "cls_w", "cls_b")
N_SLOTS, DEPTH = 5, 20


def load_head(path=CKPT):
    sd = load_checkpoint(path)["state_dict"]
    return {k: v.float().cuda() for k, v in sd.items() if k.startswith(HEAD_KEYS)}


def load_set(name):
    z = np.load(WORK / "ws" / f"{name}.npz")
    return (torch.from_numpy(z["feats"]).cuda(), torch.from_numpy(z["present"]).cuda(), z["y"])


def windows():
    slot = torch.arange(N_SLOTS).repeat_interleave(DEPTH - 2).cuda()
    centre = torch.arange(1, DEPTH - 1).repeat(N_SLOTS).cuda()
    return slot, centre


def tokens(h, feats):
    slot, centre = windows()
    x = feats.float() @ h["proj.0.weight"].T + h["proj.0.bias"]
    x = torch.nn.functional.layer_norm(x, x.shape[-1:], h["proj.1.weight"], h["proj.1.bias"])
    return x + h["slot_emb.weight"][slot] + (centre / (DEPTH - 1))[:, None] * h["pos_emb.weight"][:, 0] + h["pos_emb.bias"]


@torch.no_grad()
def head_logits(h, feats, present, return_attn=False):
    slot, _ = windows()
    tok = tokens(h, feats)
    a = torch.tanh(tok @ h["score.0.weight"].T + h["score.0.bias"]) @ h["score.3.weight"].T + h["score.3.bias"]
    a = torch.nan_to_num(torch.softmax(a.masked_fill(~present[:, slot][..., None], float("-inf")), dim=1))
    out = (torch.einsum("bwk,bwd->bkd", a, tok) * h["cls_w"]).sum(-1) + h["cls_b"]
    return (out, a) if return_attn else out


def score(y, logits, report_labels):
    """Macro AUC over findings with both classes. Report labels are binarized at 0.5 and -1 is left out."""
    p = logits.cpu().numpy()
    per = {}
    for j, lab in enumerate(LABELS):
        m = y[:, j] >= 0 if report_labels else np.ones(len(y), bool)
        t = (y[m, j] >= 0.5).astype(int)
        if 0 < t.sum() < len(t):
            per[lab] = roc_auc_score(t, p[m, j])
    return float(np.mean(list(per.values()))), per


def n_changed(h0, h1):
    return sum(int((h0[k] != h1[k]).sum()) for k in h0), sum(h0[k].numel() for k in h0)


def check():
    from extract import encode  # noqa: F401  (keeps the import path identical to the extraction run)
    from model import build_from_checkpoint, to_input
    from train import index_cache
    model = build_from_checkpoint(load_checkpoint(CKPT)).cuda().eval()
    paths, _ = index_cache([str(ROOT / "data/work/cache_v4/train_*")])
    z = np.load(WORK / "ws" / "gold.npz")
    h = load_head()
    for i in range(3):
        vol = to_input(np.load(paths[str(z["ids"][i])]))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda"):
            ref = model(vol, torch.from_numpy(z["present"][i:i + 1]).cuda()).float()
        mine = head_logits(h, torch.from_numpy(z["feats"][i:i + 1]).cuda(), torch.from_numpy(z["present"][i:i + 1]).cuda())
        print("max abs diff", float((ref - mine).abs().max()))


if __name__ == "__main__":
    check()
