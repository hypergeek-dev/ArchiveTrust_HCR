# Training and Independent Evaluation of a Swedish Historical Handwriting Recognition Model: A Comparison of Loghi-HTR and Swedish Lion Libre

**Dennis**  
*Working manuscript for co-author review*

[LaTeX version for Overleaf](ArchiveTrust_HTR_manuscript.tex)

## Abstract
This study investigates how a handwriting recognition model trained from scratch on publicly available Swedish archival material performs in comparison with Swedish Lion Libre, an established TrOCR-based model. A Loghi-HTR model was trained on approximately 562,000 historical Swedish text-line images from 11 archival collections. Its character error rate (CER) on a fixed internal validation set reached 9.98%. An external benchmark was then constructed from student-transcribed eighteenth-century Svea Hovrätt court records. A reference-completeness audit identified probable uncorrected automatic transcriptions, resulting in the exclusion of 35 pages before either model was evaluated. The final benchmark comprised 4,627 lines across 105 pages. On identical line images, Loghi achieved a CER of 32.70% and a word error rate (WER) of 67.53%, compared with 18.42% and 43.63% for Lion. Paired page-cluster bootstrap analysis yielded a 95% interval of 13.30–15.25 percentage points for the CER advantage of Lion. Further experiments showed that beam width accounted for little of the difference and that minimum-width padding did not improve recognition. Batch-dependent predictions were also identified in the Loghi inference pipeline, although the observed effect did not explain the overall performance gap. The results demonstrate the importance of external evaluation, reference quality and reproducible inference when assessing historical handwriting recognition models.

**Keywords:** historical handwriting recognition; Loghi; Swedish Lion Libre; TrOCR; external evaluation; benchmark construction; archival documents.

## 1. Introduction
Historical handwritten records are increasingly made available as digital images. Making them searchable, however, requires a transcription of their textual content. Handwritten text recognition (HTR) provides a means of producing such transcriptions at scale, but its performance depends on the material, the training data and the transcription conventions used to construct the reference. A low error rate on one dataset does not necessarily translate into a low error rate on another. This is particularly relevant to historical records, where writing styles, orthography and document condition vary considerably.

The starting point for this project was a question about the reliability of automated document recognition. An initial provider-independent OCR framework was developed to retain raw predictions, provenance and disagreements rather than only the resulting transcription. The scope was subsequently narrowed to historical Swedish handwriting and, eventually, to the training and evaluation of a dedicated HTR model.

The availability of both the Loghi toolkit [2](#ref-2) and the training material released by the Swedish National Archives (Riksarkivet) [6](#ref-6) made it possible to investigate a more specific question: how far can a model trained from scratch on publicly available Swedish historical handwriting progress, and how does its performance compare with Swedish Lion Libre on the same externally supplied material?

The purpose was not to establish a new state of the art. It was to measure the difference under documented conditions and investigate whether part of that difference could be explained by the way the model was trained or used. The study therefore includes the unsuccessful experiments rather than restricting the presentation to the best checkpoint and its final score.

The work addresses three questions: (i) how the observed validation performance changes across different Loghi training procedures; (ii) how the final model compares with Lion on a frozen external line-level benchmark; and (iii) whether specific decoding or preprocessing mechanisms explain the observed external performance gap.

## 2. Related work
HTR has been evaluated on a range of historical document collections, with dedicated benchmarks providing a common basis for comparing recognition methods [1](#ref-1). Such comparisons require attention to the definition of the input and reference. In a page-level system, errors in layout analysis, line detection and reading order may contribute to the final transcription. A line-level comparison isolates the recognition stage more directly, although differences in image preprocessing remain relevant.

Loghi is an open framework for layout analysis and text recognition in historical documents [2](#ref-2). The Loghi recognizer used here combines convolutional and recurrent components with connectionist temporal classification (CTC), which permits sequence recognition without character-level alignment during training [3](#ref-3). TrOCR instead combines an image Transformer encoder with a text Transformer decoder, using pretrained representations [4](#ref-4). Swedish Lion Libre is a TrOCR-based recognizer adapted to historical Swedish handwriting by Riksarkivet and its collaborating institutions [5](#ref-5).

The public release of Lion's training material is of particular interest in this study. It allows an alternative recognizer to be trained using material from the same published collection. It does not, however, establish that the two models have identical training histories or that any differences in recognition accuracy are attributable to architecture alone. The comparison in this paper is therefore between two recognition systems under fixed configurations, not a controlled ablation of CTC and Transformer architectures.

## 3. Training experiments
### 3.1 Training material and evaluation
The final training corpus comprised approximately 562,123 line images assembled from 11 archival collections in Riksarkivet's public Swedish Lion Libre training-data release [6](#ref-6). The experiment history is documented in the ArchiveTrust repository [7](#ref-7). A fixed set of 1,000 in-distribution validation lines was evaluated using Levenshtein-based CER and WER. This set was used consistently in the reported training comparisons. The selected checkpoint in each reported run was the validation-selected `best_val` checkpoint.

The validation set is not treated as an independent test set. A further 810-line sealed test split was not evaluated, and the original split manifests are no longer retained in the repository, although their hashes remain documented. The primary external evaluation described in Section 4 was undertaken separately after training was completed.

### 3.2 Training procedures
Three training approaches were investigated. Experiment 0 fine-tuned a pretrained Loghi model by dividing the corpus into 57 shards, with each shard processed in a separate training invocation. Examination of the training process showed that the optimizer and learning-rate schedule were recreated between invocations. What had initially been regarded as a continuous pass through the corpus was therefore not equivalent to a conventional continuous training epoch.

Experiment 1 replaced the shard-based procedure with continuous full-corpus fine-tuning. Experiment 2 used the recommended Loghi architecture and trained it from scratch, with a 124-character tokenizer. Both approaches were evaluated on the same validation set, and the earlier sharded experiment was retained as a baseline with a known methodological limitation.

**Table 1.** Best reported validation results for the three training procedures. The results reflect different training histories and should not be interpreted as a matched-compute ablation.

| Training procedure | CER (%) | WER (%) |
| –- | –-: | –-: |
| Exp. 0: sharded fine-tuning | 17.28 | 49.45 |
| Exp. 1: continuous fine-tuning (5 epochs) | 13.10 | 40.27 |
| Exp. 2: scratch training (7 epochs\*) | 9.98 | 32.73 |

\*The last epoch was a weights-only continuation following a crash, with a restarted optimizer and learning-rate schedule.

### 3.3 Training results and checkpoint selection
Table 1 shows the best observed validation scores. The scratch-trained lineage improved from 19.18% CER at epoch 1 to 10.11% at epoch 6 and 9.98% at epoch 7 (Fig. 1). The continuous fine-tuning lineage reached 13.10% at epoch 5. These are empirical results from the training procedures used; they do not establish that scratch training is generally superior to fine-tuning.

The continuous seven-epoch run was interrupted shortly after entering its final epoch. Rather than restarting the full run, training continued from the verified epoch-6 weights using a new optimizer and learning-rate schedule. The resulting checkpoint was independently evaluated on the fixed validation set, but the last epoch cannot be interpreted as an uninterrupted continuation of the preceding optimization process. Consequently, the small improvement from epoch 6 to epoch 7 cannot be used to establish convergence.

The final checkpoint, `loghi-swedish-scratch-exp2-epoch7`, was frozen and retained for the external comparison. The checkpoint and its configuration were not subsequently adapted to the external material.

**Figure 1.** Reported validation CER across the two continuous training lineages. The asterisk denotes the epoch-7 continuation with restarted optimizer state.

Training curve values (CER, %):

| Epoch | Continuous fine-tuning | Scratch training |
| –-: | –-: | –-: |
| 1 | 17.47 | 19.18 |
| 2 | 15.22 | 14.87 |
| 3 | 14.19 | 12.57 |
| 4 | 13.39 | 11.45 |
| 5 | 13.10 | 10.75 |
| 6 | – | 10.11 |
| 7 | – | 9.98 \* |

\* Weights-only continuation.

## 4. Construction of the external benchmark
### 4.1 Source material
An external collection of historical Swedish court records was supplied by Anders Hast. The delivery consisted of 14 Transkribus export jobs containing 237 page images and 10,557 text lines, with PAGE XML and ALTO annotations. The retained Svea Hovrätt records were transcribed by students. Full transcription guidelines and complete historical training provenance were unavailable.

Before evaluating the recognizers, the evaluation procedure was recorded in a benchmark protocol, including the primary decoding settings, treatment of failures, normalization rules, crop policy and the rules for modifying or excluding reference text [7](#ref-7). PAGE XML was selected as the authoritative annotation format. Collections with absent or insufficient reference text, unrelated sample documents and training/validation-labelled collections of uncertain provenance were excluded. Lines containing unresolved editorial placeholders were held outside the primary set. Outer whitespace was trimmed according to the documented decisions; internal whitespace, historical spelling, punctuation and diacritics were otherwise retained, subject to Unicode NFC normalization. The source transcription was preserved separately.

### 4.2 Reference-completeness audit
The first benchmark freeze contained 6,486 lines across 140 pages. During a subsequent completeness audit, but still before inference by either recognizer, a subset of pages was found to contain patterns consistent with uncorrected Transkribus recognition output. A seeded, stratified image-review sample supported this interpretation. Such pages could not reasonably be assumed to constitute an independently corrected reference. The decision was therefore made to exclude the affected pages rather than attempt to correct individual words after looking at recognizer output.

This decision removed 35 pages and 1,859 lines. The initial freeze was preserved as superseded evidence and a second benchmark was frozen. Table 2 shows the resulting dataset. The surviving reference text was not changed by this additional exclusion. Each line image was extracted using the bounding box of its annotated line polygon, clamped to the page where required. Both recognizers received the same crop files.

**Table 2.** Stages of benchmark construction. The first freeze was superseded before inference; only the final freeze was scored.

| Stage | Pages | Lines |
| –- | –-: | –-: |
| Original delivery | 237 | 10,557 |
| First benchmark freeze | 140 | 6,486 |
| Final benchmark freeze | 105 | 4,627 |

The final benchmark comprises four documents, 166,201 reference characters and 28,872 reference words. A partial overlap check against the known Svea Hovrätt subset of the public training collection found no strong contamination signal among the retained lines. This does not establish that neither model had previously encountered related material. In particular, both models draw on training material from the same published collection, and exact training provenance could not be fully reconstructed.

All retained pages still carry the Transkribus status `IN_PROGRESS`. The audit removed a specific source of probable reference error but did not certify the remaining transcription. The evaluation thus measures agreement with an audited reference, not agreement with an independently established error-free transcription.

## 5. Comparative evaluation
### 5.1 Recognition configurations
The two models were evaluated on the identical frozen set of line images. Loghi used the decoding configuration previously used in its validation evaluation: beam width 10, batch size 16, seed 42 and non-greedy decoding. Lion used its model-supplied generation configuration, with four beams, no-repeat n-gram size 3, length penalty 2.0, early stopping, a maximum length of 256 and sampling disabled. These settings were fixed before the primary model runs. They represent the established configuration of each model rather than equal beam widths or a search over the benchmark for the most favourable settings.

The Loghi checkpoint files were verified against their recorded SHA-256 hashes, and inference was performed using a pinned container image. Lion was loaded at Hugging Face revision `aa79fcb1850bf3155ebc442570d6c6bfc0ac8100`. Both models were run on an NVIDIA GeForce RTX 3070. The benchmark was frozen on 27 September 2026 before inference began.

### 5.2 Scoring and statistical analysis
CER and WER were calculated using Levenshtein edit distance. For characters, the corpus-level metric was calculated as

$$
\mathrm{CER}=\frac{\sum_{i=1}^{n}(S_i+D_i+I_i)}{\sum_{i=1}^{n}N_i},
$$

where $S_i$, $D_i$ and $I_i$ denote substitutions, deletions and insertions for line $i$, and $N_i$ is the number of reference characters on that line. WER was calculated analogously after splitting the text into whitespace-delimited words. Failed or missing predictions were treated as empty strings; empty output was counted separately. No line was discarded because a model produced an unsatisfactory result. Predictions were normalized to NFC with outer whitespace removed according to the fixed scoring protocol.

A paired page-cluster bootstrap was used to quantify uncertainty in the comparison. The 105 pages were sampled with replacement in 2,000 replicates (seed 20260927), retaining the pairing of model predictions within each sampled page. Corpus-level error rates and their differences were recomputed for each replicate. The reported intervals are 95% percentile intervals. Page-level resampling accounts for dependence between lines on a page, but does not establish representativeness across independent archival collections.

### 5.3 Primary results

**Table 3.** Primary results on the frozen external benchmark. Both recognizers were scored against the same 4,627 reference lines.

| Metric | Loghi | Lion |
| –- | –-: | –-: |
| CER (%) | 32.70 | 18.42 |
| WER (%) | 67.53 | 43.63 |
| Character substitutions | 21,080 | 17,926 |
| Character insertions | 762 | 3,220 |
| Character deletions | 32,506 | 9,468 |
| Empty predictions | 71 | 0 |
| Failed lines | 0 | 0 |
| Exact-line accuracy (%) | 0.89 | 7.33 |

The primary results are shown in Table 3. Lion had a CER advantage of 14.28 percentage points and a WER advantage of 23.90 percentage points. The paired 95% bootstrap intervals for Lion's advantage were 13.30–15.25 percentage points (CER) and 22.60–25.28 percentage points (WER). Lion had lower CER and WER on every retained document and page. The same direction of difference occurred in all 2,000 bootstrap replicates.

**Table 4.** CER and WER by retained Transkribus export job. These document-level results are descriptive.

| Job | Lines | Loghi CER (%) | Lion CER (%) | Loghi WER (%) | Lion WER (%) |
| –- | –-: | –-: | –-: | –-: | –-: |
| 4502443 | 397 | 39.76 | 18.82 | 73.56 | 45.50 |
| 4502444 | 776 | 30.83 | 14.12 | 69.33 | 40.32 |
| 4502445 | 2,137 | 35.83 | 23.58 | 68.24 | 48.44 |
| 4502446 | 1,317 | 26.05 | 13.62 | 62.24 | 37.55 |

The scratch-trained model's external CER of 32.70% was considerably higher than its internal validation CER of 9.98%. The internal validation result was useful for following training progress, but it did not provide a reliable estimate of the error rate on this external material. The comparison does not establish whether this difference arose mainly from changes in handwriting, annotation practice, image characteristics, model architecture or training distribution.

A separately defined sensitivity analysis treating a line-final hyphen and the corresponding continuation symbol as equivalent yielded CERs of 32.56% and 18.23% for Loghi and Lion respectively. The primary comparison was not materially altered by this convention.

## 6. Investigation of the performance gap
The primary benchmark was kept unchanged while further experiments were conducted to understand the error profile. These experiments were diagnostic and their results should not be confused with a second independent benchmark.

### 6.1 Under-production and line geometry
The most pronounced difference was the number of character deletions: 32,506 for Loghi and 9,468 for Lion. The mean per-line prediction-to-reference length ratio was 0.80 for Loghi and 0.98 for Lion. For 26.2% of Loghi predictions, the produced text was shorter than 75% of the reference length; the corresponding proportion for Lion was 3.5%. These observations indicate a systematic tendency towards under-production in the Loghi predictions rather than a difference restricted to character substitutions.

The 71 empty Loghi predictions also differed substantially in image geometry from the remaining lines. Their median crop width was 86 pixels, compared with 695 pixels for the other lines. This suggested that short or narrow images might present a particular difficulty for the recognizer. One possible explanation was that the available CTC timesteps after image resizing were insufficient for some reference sequences. The observation motivated an intervention, but was not itself sufficient to establish that mechanism.

### 6.2 Beam search and minimum-width padding
The first diagnostic varied the Loghi decoding beam width. Greedy decoding produced a CER of 33.00%, compared with 32.70% under beam width 10. Although the number of empty predictions fell from 91 to 71 with the wider beam, the difference of 0.30 CER percentage points is small relative to the 14.28-point gap between Loghi and Lion.

A second diagnostic applied a fixed minimum image width of 230 pixels to narrow crops. The intention was to test whether additional horizontal padding would reduce under-production and empty predictions. The rule was fixed before this diagnostic was run. Instead of improving recognition, padding increased the number of empty predictions from 71 to 138, while CER changed from 32.70% to 32.72%. The intervention did not support the proposed remedy. It does not exclude all possible effects of image geometry, but it contradicts the prediction made for this particular padding procedure.

**Table 5.** Secondary Loghi diagnostic results. The primary score remains unchanged.

| Configuration | CER (%) | Empty outputs |
| –- | –-: | –-: |
| Primary, beam 10 | 32.70 | 71 |
| Greedy, beam 1 | 33.00 | 91 |
| Minimum-width padding | 32.72 | 138 |

### 6.3 Batch-dependent inference
The padding experiment revealed a separate reproducibility problem. Some identical input crops produced different transcriptions when placed in different inference batches. Controlled checks confirmed that the target crop did not need to change for its prediction to change. In the pinned Loghi inference implementation, variable-width images were padded to the maximum width within a batch and a shared maximum sequence length was supplied to the CTC decoder.

A patch was implemented to pass the appropriate sequence length for each sample. Although isolated unit tests confirmed the expected behaviour of the modified decoding operation, real-crop inference remained batch-dependent. The diagnostic therefore did not resolve the mechanism. An additional possible explanation is that padded values affect the convolutional features before decoding, but this was not tested.

The observed prediction differences were generally small and did not explain the empty-output problem or establish a material explanation of the overall CER gap. The predefined stopping condition required batch dependence to be resolved before a full corrected benchmark would be run. That condition was not met, and no corrected corpus-wide CER is reported.

## 7. Discussion
One of the more relevant findings of this study is the difference between a model performing well on its own validation material and performing well on externally supplied material. The scratch-trained Loghi model reached below 10% CER during internal validation, yet on the external benchmark its error rate was more than three times as high. Reporting the internal result in isolation would have given a misleading impression of its accuracy on the Svea Hovrätt records.

The training experiments also illustrate why the orchestration of a training process is part of its methodology. A procedure that processes all training samples once may still not be equivalent to one continuous optimization epoch if the optimizer is repeatedly recreated. Similarly, restoring model weights does not restore the state of the optimization process. These distinctions affect the interpretation of a learning curve even where the resulting model checkpoint is valid for inference.

The external comparison raises a second methodological problem: the reliability of the reference transcription. The detection of probable uncorrected recognition output before scoring meant that the benchmark had to be revised. Had the original reference been accepted without inspection, it would have measured agreement with partly automatic output in addition to human-transcribed material. An audit cannot guarantee the correctness of every remaining character, but it makes the selection criteria explicit and allows other investigators to examine the decisions.

The diagnostic experiments did not account for the main difference between the two recognizers. Loghi's deletion-heavy error profile was measurable, while the proposed minimum-width padding remedy failed and wider beam search made little difference. The discovery of batch-dependent inference warrants further investigation as a reproducibility issue in its own right. It would be premature, however, to attribute the external performance difference to this issue, to the choice of CTC, or to the absence of pretraining. These factors have not been isolated experimentally.

For archival applications, a CER alone is not a measure of suitability for every use. A transcription used as a search index may tolerate errors that would be unacceptable in a scholarly edition. The present study measures recognition errors, rather than downstream retrieval effectiveness or the labour required for manual correction. Those questions would require separate evaluation.

## 8. Limitations and further work
The external benchmark is limited to four documents from one collection. The reference transcriptions were produced by students, the transcription conventions were only partly recoverable and the retained pages were not marked as final ground truth. The scores must therefore be interpreted as agreement with this particular audited reference. The overlap check was partial, and neither the full prior exposure of Lion nor the complete training split history could be reconstructed. The bootstrap intervals are conditional on the sampled pages and should not be interpreted as population-wide intervals for historical Swedish writing.

The models differ in pretraining, architecture, preprocessing, tokenization, decoding and training history. The experiments do not independently control these factors, nor do the training procedures constitute a matched-compute ablation. The final scratch checkpoint also has the optimizer-continuity limitation described above. The benchmark uses line crops derived from existing annotations and does not assess full-page segmentation or reading order.

A natural continuation would be to evaluate both recognizers across additional independently transcribed collections with documented transcription conventions, as well as to perform controlled ablations of crop geometry, preprocessing and training procedure. The remaining batch-composition effect could be investigated at the feature-extraction stage. The existing frozen result should remain separate from results obtained after any further adaptation of the models.

## 9. Conclusion
A Swedish Loghi-HTR model trained from scratch on publicly available historical handwriting reached an internal validation CER of 9.98%. On a separately supplied and audited Svea Hovrätt benchmark, it achieved 32.70% CER, compared with 18.42% for Swedish Lion Libre. The difference was consistent across the retained documents and pages. Further investigation identified under-production and batch-dependent inference in Loghi, while the tested changes to beam width and minimum crop width did not explain the main performance gap.

The study does not establish the cause of the difference or the superiority of one architecture in general. It establishes a measured comparison under documented conditions, together with a record of the limitations and the explanations that were tested. That record is particularly important when further experiments are conducted using the same benchmark.

## Data, code and reproducibility
The ArchiveTrust HTR repository [7](#ref-7) records the training reports, benchmark protocol, dataset selection decisions, manifests, primary scoring reports and secondary diagnostic reports. The frozen benchmark is identified as `svea-hovratt-2026-09-primary-v2`, and the primary run as `svea-hovratt-v2-primary-20260927T102311Z`. The final Loghi checkpoint, tokenizer, configuration and provenance manifest are archived with the project's model release [8](#ref-8). The primary run records the code revision, model identities, input hashes and prediction hashes. Raw external images and derived line crops are not included in ordinary Git history. Their redistribution and reviewer access must be confirmed with the relevant data providers before submission. Repository access and release visibility should also be verified before publication.

## Acknowledgements and contribution statement (draft)
Anders Hast contributed to the research direction and supplied the external Svea Hovrätt material. The training corpus and comparison model were made available through Riksarkivet and its collaborators; the Loghi toolkit made the alternative training experiments possible. The work described in this manuscript includes experimental design, implementation, model training, reference auditing and benchmark construction, comparative evaluation, statistical analysis and diagnostic investigation. AI coding assistants were used during implementation, auditing and experiment orchestration; AI assistance was also used in preparing this manuscript draft. The final authorship and contribution statement, including the contributions of other researchers and historians, will be agreed upon by all authors before submission. All authors must verify the reported methods and results and approve the final manuscript.

## References

<a id="ref-1"></a>
1. J. A. Sánchez, V. Romero, A. H. Toselli, M. Villegas and E. Vidal. A set of benchmarks for handwritten text recognition on historical documents. *Pattern Recognition*, 94:122–134, 2019. <https://doi.org/10.1016/j.patcog.2019.05.025>.

<a id="ref-2"></a>
2. R. van Koert, S. Klut, T. Koornstra, M. Maas and L. Peters. Loghi: An end-to-end framework for making historical documents machine-readable. In *Document Analysis and Recognition – ICDAR 2024 Workshops*, 2024. <https://doi.org/10.1007/978-3-031-70645-5_6>.

<a id="ref-3"></a>
3. A. Graves, S. Fernández, F. Gomez and J. Schmidhuber. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of ICML*, 2006. <https://doi.org/10.1145/1143844.1143891>.

<a id="ref-4"></a>
4. M. Li et al. TrOCR: Transformer-based optical character recognition with pre-trained models. *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(11):13094–13102, 2023. <https://doi.org/10.1609/aaai.v37i11.26538>.

<a id="ref-5"></a>
5. Riksarkivet. Swedish Lion Libre: historical Swedish handwriting recognition model. Model card, revision `aa79fcb`, accessed November 2026. <https://huggingface.co/Riksarkivet/trocr-base-handwritten-hist-swe-2>.

<a id="ref-6"></a>
6. Riksarkivet. Training data for Swedish Lion Libre. Dataset collection, Hugging Face, accessed November 2026. <https://huggingface.co/collections/Riksarkivet/training-data-for-swedish-lion-libre>.

<a id="ref-7"></a>
7. ArchiveTrust HTR. Project report, training experiment reports, benchmark protocol and primary evaluation artifacts. GitHub repository, documentation dated September 2026. <https://github.com/hypergeek-dev/ArchiveTrust_HCR>.

<a id="ref-8"></a>
8. ArchiveTrust HTR. Loghi Swedish scratch model, Experiment 2, epoch 7. Model release, 2026. <https://github.com/hypergeek-dev/ArchiveTrust_HCR/releases/tag/model-loghi-swedish-scratch-exp2-epoch7>.
