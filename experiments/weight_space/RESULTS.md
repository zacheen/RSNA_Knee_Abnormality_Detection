# Weight-space editing results

Run on 2026-11-20 under [PROTOCOL.md](PROTOCOL.md), on branch `exp/weight-space`. The raw log is `data/work/ws/edits_log.json` and the expert-set result is `data/work/ws/gold_result.json`, both local only.

## Outcome

None of the ten edits was kept. No edit reached the preregistered dev-A gain of 0.002, so dev-B was never consulted and the final model is the baseline.

| Set | Baseline | Final |
|---|---|---|
| dev-A, 417 report-labeled studies | 0.8693 | 0.8693 |
| dev-B, 428 report-labeled studies | 0.8841 | 0.8841 |
| 58 expert-labeled studies | 0.9102 | 0.9102 |

The final head differs from the original in 1,588 of 601,624 head parameters, which is 0.034% of the model's 4.6 million. All of them belong to the four repurposed hidden units described below, which carry no edit in the final model, so the change is functionally empty.

## What the weights showed

- Every finding gives the two non-fat-suppressed slots less than 9% of its attention, even though those slots have the largest slot embeddings. The head learned to suppress them rather than ignore them.
- Lateral OA, Medial OA, MCL and Effusion put their largest attention share on FS axial, the plane a radiologist would use least for joint space or the MCL.
- The output vectors of related findings point the same way, with cosine 0.44 to 0.52 among the three OA findings and 0.45 to 0.49 between Contusion and both MCL and Fracture.
- The LayerNorm inside the token projection holds the token's dot product with 1/gamma fixed, so that direction carries only which slot a window came from. Within a slot it varies by 0.0015 and between slots by at least 0.033.

## The mechanism

The last observation made it possible to write a per-finding, per-slot attention bias by hand.
- The four hidden units of the attention MLP with the smallest outgoing weights were zeroed, which moved dev-A by 0.000003.
- Each was rewritten as a steep tanh step on the 1/gamma direction, placed between two consecutive slots.
- A finding's outgoing weights on those four steps then add any chosen bias to each slot's attention logit.

The mechanism did what it was built to do. For example, the coronal share of Lateral OA attention rose from 0.217 to 0.407, and the sagittal share of ACL attention from 0.325 to 0.556 (`check_mech.py`).

## The ten edits

Each magnitude was fixed before scoring. Δ is the dev-A change in macro AUC, and the per-finding column lists every finding that moved by at least 0.003.

| Edit | Hypothesis in short | Δ dev-A | Per-finding change |
|---|---|---|---|
| lateral_oa_coronal | Lateral OA should read coronal images | −0.0007 | Lateral OA −0.008 |
| medial_oa_coronal | Medial OA should read coronal images | +0.0000 | none |
| lateral_meniscus_sag_cor | Meniscal tears are read on sagittal and coronal | +0.0003 | Lateral Meniscus +0.004 |
| mcl_coronal | The MCL runs in the coronal plane | −0.0007 | MCL −0.009 |
| acl_sagittal | The ACL is read on sagittal images | −0.0003 | ACL −0.004 |
| bone_nonfs | Non-FS series show marrow and degeneration | −0.0016 | Lateral OA −0.006, Fracture −0.010 |
| sharpen_focal | Focal lesions need sharper attention | +0.0006 | Lateral Meniscus +0.008, Medial Meniscus +0.004, Contusion +0.004, ACL −0.004, MCL −0.005 |
| smooth_diffuse | Diffuse findings need flatter attention | −0.0009 | PF OA −0.005 |
| fracture_from_contusion | Fracture borrows Contusion's output direction | −0.0008 | Fracture −0.009 |
| mcl_from_contusion | MCL borrows Contusion's output direction | −0.0005 | MCL −0.006 |

Ten of the twenty allowed edits were used. The rest of the budget was left unused rather than spent on variations of edits that had already failed, since sweeping magnitudes would turn the experiment back into an optimizer.

## Reading

- Edits that follow radiology knowledge moved attention a long way and moved AUC almost not at all, and more often down than up. The model's output barely depends on which plane a finding attends to, so the plane-specific reading the edits assumed is not where its errors are.
- A likely reason is that the output vectors were trained on the token mix the original attention produced. Moving the attention feeds them a mix they were not fitted to, so even a clinically better attention can lower the score.
- Every change on dev-A was below 0.002 in macro AUC and below 0.01 for any single finding. With 27 to 228 positives per finding on dev-A, changes of this size are within what resampling alone would produce, so the experiment shows no effect in either direction rather than harm.
- This fits the project's earlier finding that the weakest findings sit close to their label quality. Hand edits to the head cannot add information the labels and features do not hold.

## Limits

- Only the head was edited, and only by one agent working from its own reasoning. Edits inside the encoder were out of scope.
- Feedback came from report labels, which disagree with radiologists, so an edit that helped the true task could still have scored worse on dev-A.
- Inference used the centre crop without mirror TTA, which is why the expert-set baseline (0.9102) differs from the 0.9088 recorded for this model with TTA and three averaged epochs.
