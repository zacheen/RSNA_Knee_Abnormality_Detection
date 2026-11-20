"""Score the baseline and the edited head on the expert-labeled studies. Run once, after edits.py.

PROTOCOL.md lets no decision depend on this score, so it is not part of the edit loop.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from head import WORK, head_logits, load_head, load_set, score
f, p, y = load_set("gold")
b = score(y, head_logits(load_head(), f, p), False)
e = score(y, head_logits(torch.load(WORK / "ws" / "edited_head.pt"), f, p), False)
out = {"baseline": b[0], "final": e[0], "baseline_per": b[1], "final_per": e[1]}
(WORK / "ws" / "gold_result.json").write_text(json.dumps(out, indent=1))
print(round(b[0], 4), round(e[0], 4), {k: round(v, 3) for k, v in b[1].items()})
