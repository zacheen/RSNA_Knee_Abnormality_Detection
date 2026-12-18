<!--
Working draft of the CS 5100 final report, assembled for further editing by other AI tools.
- Text outside the ADDED markers is transcribed from Yujing Wang's Google Doc draft (final.pdf, exported 2026-12-17) without rewording.
- Text between "ADDED by Yu-Chang Shih" markers is new.
- Figures 1 to 4 are images in the Google Doc and appear here only as placeholders with their original captions.
- The guidelines cap the report at 5 pages without references. The draft was already about 5 pages, so the added sections push it over and something has to be cut.
-->

# Multimodal learning for knee abnormality detection

Team members: Yujing Wang, Yu-Chang Shih

## 1. Introduction

Knee injuries and degenerative joint disorders are common causes of pain, impaired mobility, and reduced quality of life. In 2020, knee osteoarthritis alone affected an estimated 654 million individuals aged 40 years and older worldwide [1]. Meniscal tears are also prevalent, occurring in approximately 31% of adults aged 50–90 years in the Framingham study [2]. As multiple abnormalities often coexist within the same joint, comprehensive evaluation requires detailed assessment of both osseous and soft tissue structures.

Magnetic resonance imaging (MRI) provides detailed images of ligaments, menisci, articular cartilage, and bone [3]. Radiologists integrate information across multiple imaging planes, sequences, and consecutive slices to identify and characterize abnormalities. This process can be challenging, as subtle lesions may appear on only a few slices and their visibility may vary across sequences. Previous studies have demonstrated the potential of deep learning to assist radiologists in detecting knee abnormalities and improving diagnostic performance [3, 4].

Training a classifier to detect several abnormalities in each examination poses a practical difficulty. Expert review of every finding across thousands of examinations is labor-intensive. Routine radiology reports offer a potential source of supervision, but they address specific clinical concerns. A report describing a meniscal tear, for example, may leave the presence of an effusion unclear. A model trained on these reports must therefore learn from incomplete and sometimes uncertain labels.

We studied this problem using the Radiological Society of North America (RSNA) Knee Abnormality Detection dataset [5]. Only 58 of 4,407 training examinations had expert image annotations. We developed WindowNet to detect twelve abnormalities using labels extracted from multilingual reports [6]. At inference, the model uses only MRI images and acquisition metadata.

We investigated how integrating adjacent slices and MRI sequences affected classification, how labeling decisions and incomplete reports shaped supervision, and how reliably the 58 expert-labeled examinations guided model selection. These questions are relevant to the development and evaluation of computer-aided detection systems in musculoskeletal radiology, where comprehensive annotations are costly to obtain.

## 2. Previous work and contributions

Bien et al. [3] developed MRNet to detect knee abnormalities, anterior cruciate ligament tears and meniscal tears. By evaluating readers with and without model assistance, they showed that access to predictions improved specificity for anterior cruciate ligament tears. The small panel of nine clinicians limits how confidently this benefit can be generalized.

Qiu et al. [4] extended classification to twelve abnormalities. Their model, CoPAS, compares images of the same anatomy across sequences acquired in the same plane. This approach exploits differences in tissue contrast, although separate encoders for each sequence increase the risk of overfitting when training data are limited.

A report may identify a tear without specifying which slices show it. Attention-based multiple instance learning, proposed by Ilse et al. [7], addresses this problem by learning to weight individual images from a single label for the group. Its pooling operation ignores image order, however, and cannot by itself capture continuity across slices.

Irvin et al. [8] found that the best way to handle uncertain labels in CheXpert varied by finding. Their analysis of chest radiographs motivates evaluating each abnormality separately, but leaves open how to interpret findings omitted from knee MRI reports.

<!-- ADDED by Yu-Chang Shih: start -->
Takehi et al. [16] recently proposed weight-space programming, in which a general-purpose language model reads the weights of another network and edits them directly, without gradient descent. They reported repairing small networks by editing a small fraction of their weights. Their demonstrations used tasks with a reliable success signal, which leaves open whether hand edits help when the only feedback is a noisy label.
<!-- ADDED by Yu-Chang Shih: end -->

We compared two approaches to combining MRI slices, tested alternative training labels and identified cases for expert review. We also examined whether models selected on a small development set retained their advantage on a separate evaluation sample.
<!-- ADDED by Yu-Chang Shih: start -->
Because AI coding assistants proposed most of our experiments, we audited which of their proposals the results refuted. Finally, we tested whether an AI assistant could improve a trained model by editing its weights by hand.
<!-- ADDED by Yu-Chang Shih: end -->

## 3. Methodology and results

### 3.1 Dataset and experimental setup

We trained the classifiers on 4,349 examinations [5, 9]. Of the 58 expert-labeled examinations, 29 informed report extraction and all 58 informed model selection. We therefore treated these cases as a development set and excluded run W31, which used them for training.

We measured how often a model ranked a positive examination above a negative one using the area under the receiver operating characteristic curve (AUC). We averaged AUC over findings with both classes present so that rare and common abnormalities contributed equally [5].

### 3.2 Image representation and classification performance

KneeNet encoded each slice independently, pooled features within each series using attention and concatenated the resulting vectors. All twelve findings shared one set of slice weights per series. WindowNet instead stacked three neighboring slices as input channels to a pretrained encoder to capture local anatomical continuity [9].

[Figure 1, image in the Google Doc draft]

**Figure 1.** WindowNet sampling [9]. Dark cells show each three-slice window. A stride of one yields 18 windows per series.

In the standard configuration, we sampled 20 evenly spaced slices from each of up to five series. To preserve anatomical scale, we used DICOM pixel spacing to extract a central 128 × 128 mm region and resized it to 320 × 320 pixels. WindowNet used random 288 × 288 pixel crops during training and center crops during inference [9].

We added series and relative position embeddings to each window's features. Separate attention weights for each finding allowed the model to emphasize different windows across sequences [7, 9]. Missing series received zero weight.

With ResNet-34 and the same blended labels, WindowNet achieved a local macro AUC of 0.9071 versus 0.8571 for KneeNet [9]. On the public leaderboard, a three-model WindowNet ensemble scored 0.939 and a ten-model KneeNet ensemble scored 0.893.

The advantage persisted across both evaluations. Changes in preprocessing, sampling and pooling prevent us from attributing it to any one architectural choice.

### 3.3 Report-derived supervision and model performance

We used a language model to score twelve findings from multilingual reports. The extraction instructions assigned scores from 0 to 1 according to severity and diagnostic certainty. We marked unmentioned findings as missing. When evaluating report extraction against expert annotations, we assigned missing entries a score of 0.5. During image training, we excluded missing targets from the binary cross-entropy loss [9].

We refined the instructions for four findings using 29 examinations. AUC rose from 0.691 to 0.814 for synovitis but fell from 0.958 to 0.907 for patellofemoral osteoarthritis. We retained only the revised rule for synovitis. On the remaining 29 examinations, macro AUC was 0.6496 for keyword matching, 0.8065 for the original instructions, 0.8262 for our selected version and 0.8285 for the full revision [9]. We made our selection before evaluating these cases.

For image training, we averaged available scores from our selected version and seven public label sets. We compared these blended targets with our own labels using two random seeds. With the blended targets fixed, we varied the encoder, added a convolution across windows or changed attention dropout (Figure 2).

[Figure 2, image in the Google Doc draft]

**Figure 2.** Changes in local macro AUC [9]. Circles denote label changes and squares denote model changes. The two blending comparisons use W4 and W16 as baselines. All others use W8. Shading indicates estimated variation across runs.

Across five EfficientNet-B0 runs, the standard deviation of macro AUC was 0.00336. Assuming independent runs with equal variance, twice the standard deviation of a difference is 2 × √2 × 0.00336 ≈ 0.0095. We used this range descriptively because some runs shared seeds and hardware varied.

Blending increased AUC by 0.0059 and 0.0023. Replacing EfficientNet-B0 with the larger B2 decreased AUC by 0.0067. All three differences fell within the shaded range. Only binarizing scores at 0.5 produced a larger change. Macro AUC fell from 0.9159 to 0.8994, with the largest decline for effusion (0.953 to 0.853).

Thresholding assigns the same target to scores of 0.51 and 0.99. Team Kangaroo also observed a loss of discrimination when reducing score precision [10]. On the same evidence from 58 development cases, their annotation model achieved 0.9363 macro AUC with continuous scores and 0.8832 with six categories. Their comparison evaluated annotation accuracy, whereas ours measured downstream MRI classification.

The classification experiments could not tell us which findings were most often absent from the extracted labels. We therefore examined coverage separately for each abnormality.

We compared Kim's published report labels [11] with two sets of supervision scores released by Team Kangaroo, Mix5 and focus-guided scores [12]. The original training log did not identify all seven public sources, so this analysis cannot establish the missing-label rate in our training blend.

We matched 4,349 examinations by study identifier and verified complete score tables and agreement between reconstructed and published Mix5 values within 0.000001 [13]. Kim's labeler left 14,268 of 52,188 examination–finding pairs (27.3%) unclassified. We flagged these pairs for review when both scores met a common threshold (Figure 3).

[Figure 3, image in the Google Doc draft]

**Figure 3.** Report coverage and cases selected for review [10–13]. Panel A shows the percentage of unknown labels by finding. OA denotes osteoarthritis and PF denotes patellofemoral. Panel B shows the number of unknown labels meeting both score criteria for synovitis (circles) and effusion (squares).

Raising the threshold from 0.5 to 0.7 and then to 0.9 reduced the number of flagged pairs from 280 to 110 and then to 20. At 0.5, synovitis accounted for more flags, but a larger fraction of unknown effusion labels met the threshold (49/432, 11.3%, versus 170/3,671, 4.6%). At 0.9, effusion accounted for 16 of the 20 remaining flags.

Team Kangaroo's annotation model could inspect MRI slices alongside the reports. For synovitis, the team removed references to the synovium from the text to reduce the influence of report wording [10]. This approach is particularly relevant to synovitis, which had the highest proportion of unknown labels in our audit.

The contributor of the focus-guided scores also supplied 30% of Mix5 by weight [10, 12]. The two sources may therefore share errors. Reviewing both images and reports would help distinguish an omitted finding from an extraction error or a false-positive prediction.

### 3.4 Reliability of model selection

We ranked seven individual models by local and public macro AUC [9]. The two rankings agreed on 12 of 21 model pairs (Spearman's ρ = 0.286).

[Figure 4, image in the Google Doc draft]

**Figure 4.** Ranking reversals [9]. W39 (solid dark line) led locally and P1 (dashed line) led publicly. Crossings indicate reversals.

W39 fell from first to sixth, accounting for five of nine reversals. Its local AUC (0.9301) exceeded the four-run mean (0.9127). Excluding W39 raised ρ to 0.714, whereas excluding W2 lowered it to −0.143.

**Table 1.** Public and private leaderboard macro AUC [9, 14, 15].

| Team | Public AUC | Private AUC |
|---|---|---|
| Our team | 0.944 | 0.930 |
| Team Kangaroo | 0.969 | 0.960 |

Team Kangaroo trained its published three-model group on all 4,407 cases, including the 58 with expert labels [15]. Differences in supervision, anatomical localization and ensemble design preclude attributing the score gap to that choice alone.

<!-- ADDED by Yu-Chang Shih: start -->
### 3.5 Experiments proposed by AI assistants

Most experiments in this project were proposed by AI coding assistants. Claude Code wrote and ran the pipeline, and in several rounds we also asked Codex and Gemini for ranked proposals. Their replies and the reason for each run are kept in the repository [9], which let us check afterwards which proposals the results refuted.

- **Codex proposals.** Codex expected small gains of 0.001 to 0.003 from binary targets, a convolution across windows and attention dropout, while noting that no change was likely. All three lowered local AUC (Figure 2). On the public leaderboard, the convolution scored 0.935 and attention dropout 0.934, against 0.938 for the unchanged model W8. Blending in two members trained on our own labels at a weight of 0.2 lowered the ten-model ensemble from 0.944 to 0.943.
- **Gemini proposal.** Gemini recommended training on the full 320-pixel frame instead of random crops to add diversity to the ensemble. This produced W39, the best local model and the largest reversal in Figure 4. Three more seeds of the same recipe scored 0.9026 to 0.9120 locally, so most of W39's local lead came from the seed.
- **Claude Code proposals.** Claude Code drew two proposals from ablations reported by a public competition repository. Dropping the two non-fat-suppressed series lowered local AUC from 0.9159 to 0.9086, with the largest drops for lateral osteoarthritis and the lateral meniscus. Widening the crop from 128 mm to 160 mm lowered it to 0.9033, and blending the wider-crop models into the ensemble lowered the public score to 0.943. Claude Code also expected pseudo labels from held-out folds to beat pseudo labels predicted on the training data itself, but they scored 0.937 and 0.939 on the public leaderboard.

Two patterns stood out. Ablations reported for a different pipeline did not transfer to ours, even when the settings looked close. Codex and Claude Code both expected the convolution across windows to help WindowNet because a similar convolution had helped KneeNet, so agreement between assistants built on the same evidence was not independent confirmation.

### 3.6 Editing model weights by hand

We asked whether an AI assistant could improve a trained WindowNet by reading and editing its weights directly, in the spirit of weight-space programming [16]. Claude Code designed and carried out the edits from its own reasoning, without consulting published code for the method. We fixed the protocol before any edit was scored [9].

- **Setup.** We edited the EfficientNet-B0 WindowNet trained with fold 0 held out. Its 845 held-out report-labeled examinations were split into two halves. Edits were scored on the first half, and the second half served only to catch edits that fit the first half alone. The 58 expert-labeled examinations were scored once at the end. Only the attention and output layers were edited, and an edit was kept only if it raised macro AUC on the first half by at least 0.002 without lowering the second.
- **What the weights showed.** Every finding gave the two non-fat-suppressed series less than 9% of its attention. Lateral osteoarthritis, medial osteoarthritis and the MCL put their largest share on fat-suppressed axial images, a plane less suited to those findings than the coronal plane.
- **Mechanism.** Layer normalization removes all variation along one direction of each window's features, so along that direction only the series embedding remains and identifies the window's series. We converted four nearly unused attention units into step functions on this direction. This let us set, for any finding, how strongly it attends to each series.
- **Edits.** We tried ten edits based on radiological knowledge, such as directing lateral osteoarthritis toward coronal images and the ACL toward sagittal images, sharpening attention for focal lesions and borrowing the contusion output for fracture.

The mechanism worked as designed. For example, the share of lateral osteoarthritis attention on coronal images rose from 0.217 to 0.407. Macro AUC barely moved. The best edit changed it by +0.0006, no edit reached the threshold, and no finding changed by more than 0.01. The final model therefore equaled the original, with macro AUC 0.8693 and 0.8841 on the two halves and 0.9102 on the 58 expert-labeled examinations.

Clinically motivated attention did not improve a model trained on report labels. The output weights were fitted to the mix of windows the original attention selected, so redirecting attention fed them inputs they were not trained on. The result also fits the label audit in Section 3.3. If the weakest findings are limited by their labels, editing the head cannot add the missing information.
<!-- ADDED by Yu-Chang Shih: end -->

## 4. Conclusion

WindowNet outperformed KneeNet. Binarizing labels reduced AUC in one comparison, while training variability obscured smaller differences between encoders and label sources. Local rankings were sensitive to individual models.
<!-- ADDED by Yu-Chang Shih: start -->
Proposals from AI assistants were often plausible but were refuted by our results, and hand edits to model weights redirected attention without improving accuracy.
<!-- ADDED by Yu-Chang Shih: end -->

Future work should compare label sources across encoders using matched seeds and include blinded review of flagged and unflagged cases. An independent test set could help determine how to divide expert annotations between training and validation.
<!-- ADDED by Yu-Chang Shih: start -->
Weight editing could be repeated with an image-based success signal, such as expert review of the flagged cases, instead of report labels.
<!-- ADDED by Yu-Chang Shih: end -->

## 5. Team member contributions

**Yujing Wang** conducted the literature review, evaluated model performance, analyzed experimental results, and wrote the manuscript.

**Yu-Chang Shih** developed the data preprocessing and label extraction pipelines, implemented and trained the models, conducted experiments, <!-- ADDED by Yu-Chang Shih: start -->audited the AI-proposed experiments, ran the weight-editing experiment, <!-- ADDED by Yu-Chang Shih: end -->and revised the manuscript.

Claude Code and Codex assisted with evaluation tools, analysis and writing.

## References

[1] Cui, A. et al. Global, regional prevalence, incidence and risk factors of knee osteoarthritis in population-based studies. EClinicalMedicine 29–30, 100587 (2020). doi:10.1016/j.eclinm.2020.100587.

[2] Englund, M. et al. Incidental meniscal findings on knee MRI in middle-aged and elderly persons. New England Journal of Medicine 359, 1108–1115 (2008).

[3] Bien, N. et al. Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet. PLOS Medicine 15(11), e1002699 (2018). doi:10.1371/journal.pmed.1002699.

[4] Qiu, Z. et al. Learning co-plane attention across MRI sequences for diagnosing twelve types of knee abnormalities. Nature Communications 15, 7637 (2024). doi:10.1038/s41467-024-51888-4.

[5] Radiological Society of North America. RSNA Knee Abnormality Detection. Kaggle, 2026. Competition data and evaluation.

[6] Wang, Y. and Shih, Y.-C. Multimodal learning for knee abnormality detection. CS 5100 project proposal, Northeastern University, October 2026.

[7] Ilse, M., Tomczak, J. M. and Welling, M. Attention-based deep multiple instance learning. Proceedings of Machine Learning Research 80, 2127–2136 (2018). Proceedings.

[8] Irvin, J. et al. CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. Proceedings of the AAAI Conference on Artificial Intelligence 33, 590–597 (2019). Paper.

[9] Shih, Y.-C. and project team. RSNA Knee Abnormality Detection repository, revision 6d66ae4. <!-- ADDED by Yu-Chang Shih: Sections 3.5 and 3.6 rely on report/AI_SUGGESTIONS_REFUTED.md and experiments/weight_space/, which are in revision edc850c, so this revision should be updated to edc850c or later. -->

[10] sakaku / liushuzhi, Team Kangaroo. RSNA 2026 Knee MRI Abnormality Detection: annotation procedure. Revision c0df0cb.

[11] Kim, P. RSNA Knee LLM-read report labels. Kaggle, version 1. Report verdicts in report_labels_v2.csv.

[12] liushuzhi and tascj0. RSNA Knee 1st Place – Final Training Supervision. Kaggle, version 2. Mix5 and focus-guided tables.

[13] DynaKnee project team. Label verification and Kaggle preflight log and feature-probe notebook, revision c7dbc55.

[14] Kaggle. RSNA Knee Abnormality Detection final leaderboard, retrieved 15 December 2026 through the Kaggle API (6,299 teams).

[15] Team Kangaroo. RSNA 2026 Knee MRI Abnormality Detection. Final ensemble results and training methodology. GitHub, revision c0df0cb.

<!-- ADDED by Yu-Chang Shih: start. Reference 16 comes from secondary coverage and has not been checked against the original post. Verify the authors, title and venue before submitting. -->
[16] Takehi, R., Teoh, J., Zhang, A. and Khattab, O. Weight-space programming. MIT CSAIL, November 2026.
<!-- ADDED by Yu-Chang Shih: end -->
