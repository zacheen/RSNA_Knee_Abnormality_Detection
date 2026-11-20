# Weight-space editing of a WindowNet head

An add-on experiment for the course report. An LLM agent (Claude Code) reads the weights of one trained WindowNet and edits them by hand, with no gradient descent, then checks whether the edits help on data it never used. The protocol was written on 2026-11-20 before any edit or any result was seen.

The agent works only from what it already knows about this project and about the idea of weight-space programming. It did not read the Weights Lab repository, any paper on the method, or the user's other project that ran a similar experiment, so the two attempts can be compared as independent.

## Model and data

- The edited model is the fold 0 model of the 5-fold run (`data/models/F0/kneenet_ep12.pt`), an EfficientNet-B0 WindowNet trained on cache v4 with the blended report labels.
- Fold 0 was held out of its training, so its studies (about 870) are unseen report-labeled data. They are split by a hash of the study id into dev-A and dev-B, about half each.
- The 58 expert-labeled studies were never trained on by this model.
- Inference uses the centre crop without mirror TTA, for the baseline and every edit alike.

## Roles

- **dev-A** is the only feedback the agent sees while editing. It is scored by macro AUC against the blended report labels binarized at 0.5, with unmentioned findings left out.
- **dev-B** is scored the same way but only once per accepted edit, to catch edits that fit dev-A alone.
- **The 58 expert-labeled studies** are scored once, at the end, on the baseline and on the final edited model. No decision depends on them.

## What may be edited

- Only the head, meaning `proj`, `slot_emb`, `pos_emb`, `score`, `cls_w` and `cls_b`. The encoder stays fixed, so its window features can be computed once and every edit is evaluated in seconds.
- Each edit must be stated as a hypothesis read from the weights, such as "finding k attends mostly to slot s, so damp its attention elsewhere", before it is scored.
- A per-finding bias or a positive per-finding scale of the output cannot change any per-finding AUC, so such edits are not counted.
- At most 20 edits are scored on dev-A. An edit is kept when dev-A improves by at least 0.002 and dev-B does not fall.

## What is reported

- Baseline and final macro AUC on dev-A, dev-B and the 58 expert-labeled studies, plus per-finding AUC on the 58.
- Every edit tried, its hypothesis, its dev-A change, and whether it was kept.
- The fraction of head parameters and of all parameters that changed.
