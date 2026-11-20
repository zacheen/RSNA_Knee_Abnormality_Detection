"""Encode every window of the fold 0 held-out studies and the 58 expert-labeled studies once with the F0 encoder.

The head is then re-run on these features for every weight edit, so an edit costs seconds instead of an encoder pass.

Usage (cache v4 env vars as in data/logs/run_W9.sh)
  python experiments/weight_space/extract.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from config import DATA_ROOT, LABELS, WORK  # noqa: E402
from model import build_from_checkpoint, load_checkpoint, to_input  # noqa: E402
from report_labels import load_labels  # noqa: E402
from train import index_cache  # noqa: E402

CKPT = ROOT / "data/models/F0/kneenet_ep12.pt"
OUT = WORK / "ws"


def split_ids(paths):
    """Fold 0 of the 5-fold run, rebuilt exactly as train.py --folds 5 --fold 0 builds it, then halved by study id."""
    rep = load_labels(WORK / "report_labels_blend.jsonl")
    tr = pd.read_csv(DATA_ROOT / "train.csv").set_index("StudyInstanceUID")
    gt = tr[tr[LABELS].notna().all(axis=1)][LABELS].astype(np.float32)
    train_ids = [u for u in paths if u in rep.index and u not in set(gt.index)]
    fold = [u for u in train_ids
            if int(hashlib.md5(str(tr.at[u, "Report"]).strip().lower().encode()).hexdigest(), 16) % 5 == 0]
    half = {u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in fold}
    return ({"devA": [u for u in fold if half[u] == 0], "devB": [u for u in fold if half[u] == 1],
             "gold": [u for u in paths if u in gt.index]}, rep, gt)


@torch.no_grad()
def encode(model, vol):
    """The window features WindowNet.forward computes in eval mode, before proj."""
    p, d, h, w = vol.shape
    c = min(model.crop, h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    vol = vol[..., y0:y0 + c, x0:x0 + c]
    slot = torch.arange(p, device=vol.device).repeat_interleave(d - 2)
    centre = torch.arange(1, d - 1, device=vol.device).repeat(p)
    win = vol[slot[:, None], centre[:, None] + torch.arange(-1, 2, device=vol.device)]
    x = (win - model.mean) / model.std
    return torch.cat([model.encoder(x[i:i + model.chunk]) for i in range(0, len(x), model.chunk)])


def main():
    device = torch.device("cuda")
    paths, present = index_cache([str(ROOT / "data/work/cache_v4/train_*")])
    sets, rep, gt = split_ids(paths)
    model = build_from_checkpoint(load_checkpoint(CKPT)).to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in sets.items():
        feats = []
        for i, u in enumerate(ids):
            with torch.autocast("cuda"):
                feats.append(encode(model, to_input(np.load(paths[u])).to(device)).half().cpu())
            if i % 100 == 0:
                print(name, i, len(ids), flush=True)
        y = (gt if name == "gold" else rep).loc[ids, LABELS].to_numpy(np.float32)
        np.savez(OUT / f"{name}.npz", feats=torch.stack(feats).numpy(), present=np.stack([present[u] for u in ids]),
                 y=y, ids=np.array(ids))
        print("saved", name, len(ids), flush=True)


if __name__ == "__main__":
    main()
