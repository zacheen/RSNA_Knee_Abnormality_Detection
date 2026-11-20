"""Print each slot edit's attention mass per slot, before and after, on dev-A.

Confirms the six slot edits move attention to the intended slots. Each edit is applied alone to the freed head.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from head import head_logits, load_head, load_set, windows
from edits import EDITS, K, apply, clone, free_units, install_slot_steps
f, p, y = load_set("devA"); slot, _ = windows()
h = load_head(); u = free_units(h); o = install_slot_steps(h, u)
def mass(hh, k):
    _, a = head_logits(hh, f, p, return_attn=True)
    return [round(float(a[:, slot == s, k].sum(1).mean()), 3) for s in range(5)]
for name, _, spec in EDITS[:6]:
    t = clone(h); apply(t, u, o, spec, {})
    for fnd in spec[1]:
        print(f"{name:24s} {fnd:16s} before {mass(h, K[fnd])} after {mass(t, K[fnd])}")
