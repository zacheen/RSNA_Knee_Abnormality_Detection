# Edit instructions for the CS 5100 final report

<instructions_for_editor>
You are editing the Google Doc titled "RSNA", which holds the final report "Multimodal learning for knee abnormality detection" by Yujing Wang and Yu-Chang Shih.

Rules.
1. Apply the edits in the group CORE in the order given. Each edit names an action, a location, the exact text to find and the exact replacement.
2. Every FIND string is copied verbatim from the current document. Match it exactly, except that the document uses curly apostrophes where this file uses straight ones, as in "Team Kangaroo's". If a FIND string is not found, stop and report which edit failed instead of guessing.
3. Change nothing outside the FIND strings. Keep the existing fonts, heading styles, citation numbers, figures and Table 1.
4. INSERT_AFTER means add the new text as a new paragraph directly after the paragraph that contains the FIND string. NEW_HEADING lines use the same heading style as the existing "3.4" heading.
5. Do not reword any REPLACE text. Do not add colons, semicolons or em dashes to it.
6. After CORE, apply the group LAYOUT. Then check the page count. The body must end on page 5, with References starting on page 6 or later. Only if the body still runs past page 5, apply the group FALLBACK.
</instructions_for_editor>

<group name="CORE">

<edit id="1" action="REPLACE" location="Section 2, last paragraph">
<find>retained their advantage on a separate evaluation sample.</find>
<replace>retained their advantage on a separate evaluation sample. We then combined multiple encoder families into our final ensemble, evaluated negative architectural and preprocessing ablations, and tested whether direct weight editing could redirect attention to improve accuracy.</replace>
<reason>The contributions paragraph did not mention the final ensemble, the failed ablations or the weight-editing experiment.</reason>
</edit>

<edit id="2" action="REPLACE" location="Section 3.2">
<find>With ResNet-34 and the same blended labels, WindowNet achieved</find>
<replace>With ResNet-34 (W2) and the same blended labels, WindowNet achieved</replace>
<reason>Figure 4 lists W2 without defining it.</reason>
</edit>

<edit id="3" action="REPLACE" location="Section 3.3, Thresholding paragraph">
<find>Team Kangaroo also observed a loss of discrimination when reducing score precision [10]. On the same evidence from 58 development cases, their annotation model achieved 0.9363 macro AUC with continuous scores and 0.8832 with six categories. Their comparison evaluated annotation accuracy, whereas ours measured downstream MRI classification.</find>
<replace>Team Kangaroo also reported lower annotation AUC on the 58 development cases when reducing precision from continuous scores (0.9363) to six categories (0.8832), whereas our comparison measured downstream MRI classification [10].</replace>
<reason>Shorter with every number and the distinction between annotation accuracy and downstream classification kept.</reason>
</edit>

<edit id="4" action="INSERT_BEFORE" location="Section 3.3, before the paragraph that starts with the FIND string">
<find>The classification experiments could not tell us which findings were most often absent from the extracted labels.</find>
<replace>Other model and preprocessing changes also failed to improve on baseline W8 (0.9159 local, 0.938 public) [9]. Adding a cross-window convolution (W46) or attention dropout (W47) lowered both local AUC (Figure 2) and public AUC (0.935 and 0.934). Dropping the two non-fat-suppressed series lowered local AUC to 0.9086, and widening the crop to 160 mm lowered it to 0.9033. Out-of-fold pseudo labels trailed in-sample pseudo labels publicly (0.937 versus 0.939). AI assistants proposed these runs, and ablations drawn from another competition pipeline or from KneeNet failed to transfer to WindowNet.</replace>
<reason>Figure 2 shows W46 and W47 but the text never reported their results. The guidelines ask to report and explain failed ideas.</reason>
</edit>

<edit id="5" action="DELETE" location="Section 3.3, the paragraph that starts with We matched">
<find>We matched 4,349 examinations by study identifier and verified complete score tables and agreement between reconstructed and published Mix5 values within 0.000001 [13]. </find>
<replace></replace>
<reason>A data-integrity check that costs two lines. Reference 13 stays cited in the Figure 3 caption. Keep the rest of the paragraph, which starts with "Kim's labeler left".</reason>
</edit>

<edit id="6" action="REPLACE" location="Section 3.3, the last two paragraphs, merged into one">
<find>Team Kangaroo's annotation model could inspect MRI slices alongside the reports. For synovitis, the team removed references to the synovium from the text to reduce the influence of report wording [10]. This approach is particularly relevant to synovitis, which had the highest proportion of unknown labels in our audit.

The contributor of the focus-guided scores also supplied 30% of Mix5 by weight [10, 12]. The two sources may therefore share errors. Reviewing both images and reports would help distinguish an omitted finding from an extraction error or a false-positive prediction.</find>
<replace>Team Kangaroo's annotation model could inspect MRI slices alongside the reports, and for synovitis, which had the highest unknown-label rate in our audit, the team removed references to the synovium from the text to reduce the influence of report wording [10]. The contributor of the focus-guided scores also supplied 30% of Mix5 by weight [10, 12], so the two sources may share errors, and reviewing both images and reports would help distinguish an omitted finding from an extraction error or a false-positive prediction.</replace>
<reason>Same content in one paragraph, saving about three lines.</reason>
</edit>

<edit id="7" action="REPLACE" location="Section 3.4 heading">
<find>3.4 Reliability of model selection</find>
<replace>3.4 Model selection and final ensemble</replace>
<reason>The section now also describes the final ensemble.</reason>
</edit>

<edit id="8" action="REPLACE" location="Section 3.4, paragraph after Figure 4">
<find>W39 fell from first to sixth, accounting for five of nine reversals. Its local AUC (0.9301) exceeded the four-run mean (0.9127).</find>
<replace>W39, a Gemini-suggested full-frame model trained without random cropping, fell from first locally (0.9301) to sixth publicly (0.931), accounting for five of nine reversals [9]. Three additional seeds scored 0.9026 to 0.9120 locally (four-run mean 0.9127).</replace>
<reason>Defines W39 where Figure 4 introduces it and shows that its local lead came from the seed.</reason>
</edit>

<edit id="9" action="INSERT_AFTER" location="Section 3.4, after the paragraph that ends with the FIND string and before Table 1">
<find>whereas excluding W2 lowered it to −0.143.</find>
<replace>To combine complementary representations, our final submission averaged ten WindowNet models across three encoder families [9]. Group A used five EfficientNet models (three B0 runs including in-sample pseudo-labeled P1, one B2 run, and one full-frame B0 run), and Group B used four EfficientNetV2-B0 seeds and one ConvNeXt-Nano model. Group A scored 0.943 publicly and 0.9202 locally, while Group B scored 0.942 publicly with our highest local ensemble score of 0.9245. Together they reached 0.944 publicly, and adding six more models or blending full-frame and alternate-cache models remained saturated at 0.944.</replace>
<reason>Table 1 reports 0.944 and 0.930, but the draft never described the model that produced them. This is the largest gap against the guideline to show every critical step.</reason>
</edit>

<edit id="10" action="REPLACE" location="Section 3.4, paragraph after Table 1">
<find>Team Kangaroo trained its published three-model group on all 4,407 cases</find>
<replace>Both teams scored lower on the private leaderboard, by 0.014 for us and 0.009 for Team Kangaroo. Team Kangaroo trained its published three-model group on all 4,407 cases</replace>
<reason>Table 1 shows the public to private drop, but no text discussed it.</reason>
</edit>

<edit id="11" action="INSERT_AFTER" location="End of Section 3.4, after the paragraph that ends with the FIND string and before the heading 4. Conclusion">
<find>preclude attributing the score gap to that choice alone.</find>
<replace>NEW_HEADING 3.5 Attention analysis and direct weight editing

Inspecting a fold-held-out EfficientNet-B0 WindowNet showed that every finding gave the two non-fat-suppressed series under 9% of its attention, while lateral and medial osteoarthritis and medial collateral ligament findings focused most on fat-suppressed axial images [9]. Under a fixed rule on 845 held-out report-labeled examinations split into halves (417 and 428), Claude Code edited only the attention and output layers without retraining. Turning four nearly unused attention units into series detectors let ten radiology-guided edits shift attention as intended (lateral osteoarthritis coronal share rose from 0.217 to 0.407), but the best edit added only 0.0006 macro AUC against the 0.002 threshold, leaving the model unchanged. Because the output layer was fitted to the original attention pooling, shifting attention changed its pooled inputs without retraining the classifier.</replace>
<reason>A short negative result with an explanation, which the guidelines welcome. FALLBACK removes this section first if the page limit is exceeded.</reason>
</edit>

<edit id="12" action="REPLACE" location="Section 4, first paragraph">
<find>Local rankings were sensitive to individual models.</find>
<replace>Local rankings were sensitive to individual models. Combining three encoder families produced our best public score before saturating at 0.944, while several cross-pipeline ablations failed to transfer and direct weight edits redirected attention without improving accuracy.</replace>
<reason>The conclusion must summarize the added contributions.</reason>
</edit>

<edit id="13" action="REPLACE" location="Section 5, Yu-Chang Shih">
<find>conducted experiments, and revised the manuscript.</find>
<replace>conducted experiments, built the final ensemble, ran the weight-editing experiment, and revised the manuscript.</replace>
<reason>Credits the added work.</reason>
</edit>

<edit id="14" action="REPLACE" location="Section 5, last line">
<find>Claude Code and Codex assisted with evaluation tools, analysis and writing.</find>
<replace>Claude Code, Codex and Gemini proposed experiments and assisted with evaluation tools, analysis and writing.</replace>
<reason>Edits 4 and 8 now name Gemini and the AI-proposed runs.</reason>
</edit>

<edit id="15" action="REPLACE" location="References, entry [9]">
<find>RSNA Knee Abnormality Detection repository, revision 6d66ae4.</find>
<replace>RSNA Knee Abnormality Detection repository. GitHub. https://github.com/zacheen/RSNA_Knee_Abnormality_Detection</replace>
<reason>Point to the public repository root so the submitted code is the current version. Also change the existing hyperlink on "RSNA Knee Abnormality Detection repository" to https://github.com/zacheen/RSNA_Knee_Abnormality_Detection</reason>
</edit>

</group>

<group name="LAYOUT">

<edit id="L1" action="RESIZE" location="Figure 1">
<detail>Reduce the height of Figure 1 by 40 to 50 percent, keeping the window and slice labels legible.</detail>
<reason>It is a schematic, so a smaller version loses no information.</reason>
</edit>

<edit id="L2" action="RESIZE" location="Figures 2 and 4" condition="only if the body still runs past page 5 after L1">
<detail>Reduce the height of Figure 2 and Figure 4 by 15 to 20 percent, keeping all labels legible.</detail>
</edit>

</group>

<group name="FALLBACK" condition="apply only if the body still runs past page 5 after LAYOUT">

<edit id="F1" action="DELETE" location="Section 3.5">
<detail>Delete the whole section added by edit 11, both the heading "3.5 Attention analysis and direct weight editing" and its paragraph.</detail>
</edit>

<edit id="F2" action="REPLACE" location="Section 2, last paragraph">
<find>into our final ensemble, evaluated negative architectural and preprocessing ablations, and tested whether direct weight editing could redirect attention to improve accuracy.</find>
<replace>into our final ensemble and evaluated negative architectural and preprocessing ablations.</replace>
</edit>

<edit id="F3" action="REPLACE" location="Section 4">
<find>while several cross-pipeline ablations failed to transfer and direct weight edits redirected attention without improving accuracy.</find>
<replace>while several cross-pipeline ablations failed to transfer.</replace>
</edit>

<edit id="F4" action="REPLACE" location="Section 5">
<find>built the final ensemble, ran the weight-editing experiment, and revised the manuscript.</find>
<replace>built the final ensemble, and revised the manuscript.</replace>
</edit>

</group>

<final_checks>
1. The body ends on page 5 and References start on a new page.
2. Every number in the inserted text matches the replace strings above exactly.
3. Report which edits were applied, which failed to match, and whether FALLBACK was needed.
</final_checks>
