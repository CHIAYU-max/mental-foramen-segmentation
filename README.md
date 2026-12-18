# Mental foramen and inferior alveolar canal segmentation on panoramic radiographs

Before implant surgery in the lower premolar region, the surgeon has to avoid the mental foramen (the nerve exit)
and the inferior alveolar canal. This project finds both automatically on dental panoramic radiographs, reports which
tooth the foramen lies beneath, and refers cases it cannot answer reliably to a clinician. It is done in collaboration
with dentists at Linkou Chang Gung Memorial Hospital.

The radiographs and annotations are clinical data and are **not** included. This repository holds the code only.

## Contents

The sections follow the research flow:

1. [Pipeline](#1-pipeline): the two-stage chain from radiograph to tooth position or referral
2. [Data and evaluation](#2-data-and-evaluation): dataset, splits, hit-rate definition
3. [Segmentation model: U-Net against YOLO-seg](#3-segmentation-model-u-net-against-yolo-seg): main results, hit-threshold sensitivity, visibility
4. [Design choices](#4-design-choices): ablation, learning curve, preprocessing, image-quality fixes
5. [Uncertainty and referral](#5-uncertainty-and-referral): ensemble disagreement as a referral score
6. [Tooth position](#6-tooth-position): Tebo & Telford rule, missing-tooth and numbering flags, system-level referral
7. [Deployment](#7-deployment): INT8 cascade, latency, compute against accuracy, robustness, laptop timing
8. [Hardware](#8-hardware): rooflines, accelerator model, low-bit and 2:4 sparsity, fixed point

Reference: [Main scripts](#main-scripts) · [Layout](#layout) · [Credits](#credits)

## 1. Pipeline

![Two-stage pipeline from panoramic radiograph to foramen, tooth position and clinician review](docs/figures/pipeline.svg)

```
panoramic radiograph
 └─ stage 1: YOLOv8s-seg tooth instance segmentation (imgsz 1024)                 stage1/fdi_cropped.py
     └─ filtering → upper / lower jaw split (k-means) → FDI tooth numbering
         └─ left and right ROI around teeth 34–36 / 44–46, down to the mandible's lower border
             └─ unsharp mask                                                        data/mf_unsharp_mask.py
                 └─ stage 2: segment the mental foramen (mf) and the canal (ian)
                     ├─ U-Net with a ResNet34 encoder, 512 × 512                   stage2/kfold_unet_variants.py
                     └─ YOLO-seg (v8 / 11 / 26, n / s, imgsz 1280)
                         └─ keep the largest foramen region (lcc)                  stage2/mf_postproc.py
                             └─ foramen centroid, hit rate, tooth position (Tebo & Telford)  position/mf_position.py
                                 └─ referral: numbering flags, boundary margin      position/position_referral.py
```

The deployed version of the whole chain is one script, `deployment/deploy_pipeline.py` ([section 7](#7-deployment)).

<sub>[↑ Contents](#contents)</sub>

## 2. Data and evaluation

559 ROIs cropped from at least 294 panoramic radiographs, 5-fold cross-validation grouped by patient and source
radiograph (`stage2/kfold_pano.py`), plus an independent test set of 137 ROIs. A foramen counts as found ("hit") when the
predicted centroid lies within the ground-truth foramen's equivalent radius. Unless stated otherwise: five training seeds,
the test set scored with a five-fold pixel-wise majority vote, keeping only the largest connected foramen region (lcc).

A manual review found 8 same-patient pairs (different visits) across cross-validation folds and none between the test set
and training. Excluding them keeps the U-Net lead below at +3.2 to +3.5 points (p ≤ 0.0004; `data/find_same_patient_cv.py`).

Stage 1 has no tooth-level ground truth on the patient test set, so it is checked at the level of the pipeline: the automatic
crop contains the annotated foramen in 137 of 137 test ROIs (95% CI 97.3–100%) and produces an ROI for 204 of 206 sides of
the test radiographs. Over all 851 radiographs, without the selection of the test set, 10.0% of sides get no ROI, mostly
with many missing teeth (`stage1/stage1_eval.py`, `stage1/stage1_failures.py`).

<sub>[↑ Contents](#contents)</sub>

## 3. Segmentation model: U-Net against YOLO-seg

| Model | Test hit rate | Test mf Dice | Test ian Dice |
| --- | --- | --- | --- |
| U-Net (ResNet34) | 93.0 ± 0.8% | 0.712 | 0.683 |
| YOLO26s-seg (best of six YOLO models) | 87.7 ± 1.7% | 0.707 | 0.685 |

All seven models with seed 0 (five-fold cross-validation and the test-set five-fold vote, lcc). YOLO26s was chosen for
the five-seed comparison above before the other seeds were run:

| Model (seed 0) | CV hit rate | CV mf Dice | CV ian Dice | Test hit rate | Test mf Dice | Test ian Dice |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net (ResNet34) | **87.1%** | **0.715** | 0.642 | **94.2%** | **0.720** | 0.680 |
| YOLOv8n-seg | 81.6% | 0.676 | 0.577 | 85.4% | 0.676 | 0.640 |
| YOLOv8s-seg | 78.2% | 0.663 | 0.598 | 85.4% | 0.664 | 0.645 |
| YOLO11n-seg | 82.3% | 0.691 | 0.614 | 84.7% | 0.699 | 0.657 |
| YOLO11s-seg | 83.0% | 0.700 | 0.613 | 87.6% | 0.719 | 0.665 |
| YOLO26n-seg | 82.5% | 0.697 | 0.637 | 86.1% | 0.700 | **0.685** |
| YOLO26s-seg | 82.5% | 0.695 | **0.647** | 89.8% | 0.714 | 0.682 |

- With the five seeds pooled and a patient-level bootstrap, the U-Net finds more foramina: +5.3 points on the test
  set (95% CI 2.4–8.5, p = 0.0005) and +3.8 points in cross-validation (95% CI 2.1–5.6, p < 0.001). Dice is not
  significantly different (`analysis/pano_stats.py`, `analysis/seed_bootstrap.py`).
- The gap holds at hit thresholds of 1–2 radii, but not at 0.5 radii on the test set (+2.9 points, p = 0.21), and the
  median localization error is no better than YOLO26s. The U-Net wins by making fewer large errors, not by being more
  precise (`analysis/hit_threshold.py`).

![Hit rate by distance threshold for U-Net and YOLO26s](docs/figures/hit_threshold.svg)

- Accuracy is limited by how visible the foramen is: on images graded as visible, Dice reaches 0.84, above the
  annotator's own repeat agreement (0.79), and only 4 of the 236 visible cross-validation ROIs are missed
  (`analysis/pano_visibility.py`, `stage2/visible_headroom.py`). The U-Net's lead over YOLO26s lies in the images graded
  as not visible (cross-validation, U-Net five seeds against YOLO26s seed 0: 78.3% against 71.8%; visible: 98.2% against 97.0%).

![Hit rate and Dice by visibility grade](docs/figures/visibility.svg)

<sub>[↑ Contents](#contents)</sub>

## 4. Design choices

The ablation, learning curve and preprocessing comparison were first run on an earlier patient-level split with one seed. They were re-run on the
current split with three to five seeds and lcc (`stage2/kfold_pano.py --unet-config / --train-frac / --variant`), so they compare directly with the table above.

- Strong augmentation matters most: without it the cross-validation hit rate drops 2.3 points (95% CI 0.9–3.7, p = 0.001) and both
  Dice scores drop. ImageNet pretraining leaves the hit rate unchanged (p = 0.83) but raises the canal Dice by about 0.02.

![Foramen hit rate of the ablation variants](docs/figures/ablation.svg)

- The hit rate levels off at about 75% of the training data (75% to 100%: +0.1 points in cross-validation, p = 0.91).

![Foramen hit rate by number of training ROIs](docs/figures/learning_curve.svg)

- A larger ResNet50 encoder does not help (seed 0, cross-validation against ResNet34: hit rate −0.9 points, 95% CI −2.9
  to +1.1; mf Dice −0.019, p = 0.013; ian Dice −0.016, p = 0.001), so ResNet34 is kept.
- Neither a hybrid encoder nor extra position cues help (seed 0, five folds, cross-validation hit rate against ResNet34; the
  criterion fixed before training was a lower 95% bound above zero):
  - a SegFormer MiT-b2 transformer encoder with the same U-Net decoder (27.5 M parameters against 24.5 M): −0.18 points
    (95% CI −2.48 to +2.06); test mf Dice −0.032 (95% CI −0.057 to −0.011);
  - the stage-1 tooth masks (all lower teeth, and the premolars) as two extra input channels: −1.25 points (−3.45 to +1.09),
    with more ROIs left without any foramen prediction;
  - a foramen-centre heatmap head (Gaussian with the foramen's own radius) that picks which predicted region to keep:
    −0.36 points (−2.56 to +1.84); it turns some far misses into near misses or empty predictions.

  All three match ResNet34 on ROIs where the foramen is visible and differ only where it is not, which points to the image,
  not the architecture, as the limit (`stage2/kfold_unet_variants.py` configurations `mit_b2_aug`, `r34_imagenet_aug_tooth`,
  `r34_imagenet_aug_heat`; `stage2/tooth_prior.py`, `stage2/arch_prior_eval.py`).
- Three more training-side changes failed the same criterion (2–3 Dec 2026):
  - attention gates on the four skip connections (Attention U-Net, 0.13 M extra parameters, initialized to match
    ResNet34 exactly): +0.36 points (95% CI −1.72 to +2.44); test −1.46 points (−4.44 to +1.45);
  - self-supervised pretraining by masked reconstruction (60% of 32×32 patches, 400 epochs) on 1,018 unlabeled ROIs
    from radiographs unrelated to any labeled image, then the usual fine-tuning: +0.36 points (−1.96 to +2.48), but the
    test hit rate fell by 3.65 points (−6.82 to −0.76), all in ROIs where the foramen is not visible;
  - nnU-Net v2 (2D, ResEnc-M plan, 100 epochs, default inference with mirroring) trained on our five folds: +0.18 points
    (−2.19 to +2.60); test −5.11 points (−9.23 to −0.76), again all in the not-visible ROIs, where six had no output.

  The nnU-Net baseline was run to check that our recipe (ResNet34, ImageNet weights, strong augmentation, largest
  component) misses nothing a self-configuring framework would find; it matches on visible foramina and is worse
  elsewhere (`stage2/kfold_unet_variants.py` configurations `r34_imagenet_aug_attn`, `r34_imagenet_aug_ssl`;
  `stage2/ssl_pretrain.py`, `stage2/nnunet_run.py`).
- CLAHE does not beat the light unsharp mask.

![CLAHE minus unsharp mask, with confidence intervals](docs/figures/preprocessing.svg)

- Low image quality is the main source of misses, but none of the fixes tried helped on the original data: histogram
  matching, z-score, gamma test-time augmentation and other region choices at inference; quality augmentation and
  oversampling the harder batch in training (the test hit rate dropped about 3 points). A separately trained visibility
  classifier does not flag misses better than the ensemble's own disagreement, and a classical detector (scale-normalized
  dark-blob response plus a position prior, no neural network) finds 52–66% of foramina against the U-Net's 88–93%
  (`stage2/quality_errors.py`, `stage2/quality_methods.py`, `stage2/quality_train_eval.py`, `stage2/quality_gate.py`).

<sub>[↑ Contents](#contents)</sub>

## 5. Uncertainty and referral

Disagreement among models trained with different seeds flags uncertain cases without labels: referring the 10%
most uncertain ROIs to a clinician raises the hit rate on the rest from 87.8% to 94.0% in cross-validation (gain
95% CI 4.6–8.2 points) and from 92.7% to 97.6% on the test set (gain 95% CI 1.4–7.8 points; five seeds pooled into one
vote) (`analysis/pano_uncertainty.py`, `analysis/uncertainty_ci.py`).

![Hit rate on retained ROIs by share referred to a clinician](docs/figures/referral.svg)

As a single number, the area under the risk–coverage curve (misses, ROIs kept in order of disagreement) is 0.040 in
cross-validation (95% CI 0.018–0.067; random order 0.122, perfect order 0.008) and 0.015 on the test set (0.002–0.035;
random 0.073, perfect 0.003).

**Comparison with studies that exclude unclear images.** Published foramen detectors usually drop radiographs on which
experts cannot locate the foramen. Here the foramen was judged visible on 42% of ROIs. Restricted to those, the hit rate
is 98.3% in cross-validation and 100% on the test set, against 87.8% and 92.7% on all ROIs, so numbers from such studies
should be compared with the first pair. Keeping the same 42% chosen by lowest disagreement instead of by a person gives
97.5% and 98.3%, not significantly different from the visibility-based choice (−0.8 points, 95% CI −3.2 to +1.8; −1.7,
−5.5 to 0.0) (`analysis/lit_compare.py`).

**Referral thresholds with a guarantee.** Calibrating the disagreement threshold on cross-validation with conformal risk
control bounds the expected share of ROIs that are accepted but missed. At a 5% bound the test set keeps 86.1% of ROIs
with 2.0% accepted misses; at 3%, 63.8% with 1.3%; no test run exceeded its bound (each test fold's five-seed ensemble
counted as one run). The same calibration does not carry over to tooth position: thresholds set on cross-validation
exceeded their bound on the test set (exploratory; `analysis/conformal_refer.py`).

<sub>[↑ Contents](#contents)</sub>

## 6. Tooth position

Tooth position follows Tebo & Telford: which tooth the foramen lies beneath, judged from tooth-axis lines drawn by stage 1
(one annotator, test set).

- 103 of 132 foramina have normal dentition. On those, the full pipeline (stage-1 ROI, U-Net, lcc, tooth-axis rule) gives
  the annotator's answer for 90.8 ± 0.5% over five seeds (seed 0: 92 / 102 = 90.2%, 95% CI 83.8–96.0, bootstrap by radiograph),
  and automatically cropped ROIs give the same answers as manual ones. The rule alone on the ground-truth foramen agrees on
  98 / 103; the 5 disagreements lie just past the rule's boundary and were relabeled after review (rule 103 / 103, pipeline
  95.7%), which is reported separately because the review came after seeing the rule (`position/position_report.py`,
  `position/position_seeds.py`). All tooth-position numbers in this README are against these original labels; a blinded
  re-labelling of the test set is in progress.
- The U-Net's lead over YOLO26s carries over to tooth position: +3.3 points (95% CI 0.4–6.6). The quantized, fixed-point
  and smaller models of sections 7–8 show no loss in tooth position (all CIs include 0).
- Missing teeth (21) and wrong FDI numbering (8), 22% of the foramina, have no valid answer. Two flags send a side to review:
  two tooth numberings (stage 1 and a 32-class tooth model) disagree on teeth x4–x6, or the side has fewer teeth than the
  other side (`position/fdi_flag.py`, `position/side_count_flag.py`). A third rule refers foramina whose centroid lies within
  0.138 half-widths of a decision boundary; the threshold is the 10th percentile on cross-validation predictions, set before
  looking at the test set (`position/position_referral.py`, `position/referral_combo.py`). Since 6 Dec 2026 a fourth flag
  refers a side when the gap between adjacent tooth centres next to x3–x6 is at least 1.8 times the quadrant's mean gap,
  which catches missing teeth whose space is still open; the threshold is the 99th percentile on normal non-test sides
  (`position/gap_flag.py`, `deploy_pipeline.py --gap-flag`, on by default).
- Over all test sides, including abnormal ones, these rules cut silent errors (a wrong answer that is not referred) from
  27% to 6.4%, at the cost of referring 39% of sides (full decoder, first three rules). With the deployed slim decoder
  the first three rules give 7.2% silent errors at 37.9% referred, and the gap flag brings that to 5.6% (2.9% with the
  adjudicated labels) at 41.2% referred (section 7):

![Share of sides answered correctly, answered wrongly, or referred](docs/figures/system_referral.svg)

- What is left comes from stage 1, not from the foramen model. With the adjudicated labels every remaining silent error is
  an abnormal side the flags missed, and the largest share of unnecessary referrals is the two numberings disagreeing on a
  normal side (`deployment/bottleneck.py`, `position/flag_patterns.py`). Under synthetic image changes, stage 1 is far more
  sensitive than stage 2: 77% of the changed answers come from a tooth-axis line jumping to another tooth or disappearing
  after a tooth is detected or numbered differently. Re-running stage 1 on the mirrored radiograph and referring when the
  answers differ catches some of these, but adds 0.36 s and is left as an option (`stage1/stage1_lines_robust.py`,
  `stage1/stage1_flag_robust.py`, `deployment/deploy_pipeline.py --flip-flag`).
- Not adopted: correcting the predicted foramen's width or centroid (no systematic bias; `position/position_improve.py`).
- The tooth-position definition is moving from the Tebo & Telford tooth axes to a midline rule between adjacent teeth
  (decided 18 Nov 2026; `position/position_rules.py`, with its own boundary-margin threshold). Its details are being
  finalized on a development set together with the blinded re-labelling, so the numbers in this README still use the
  tooth-axis rule and `--rule` keeps it as the default for now (`position/midline_rule.py`, `position/midline_teeth32.py`).
  A root-count anchor flag (the first two-rooted tooth from x4 on should be x6; `position/root_count.py`, designed on
  non-test sides only) was checked once on the test set with pre-set criteria and not adopted: on top of the 32-class and
  gap flags it referred no additional abnormal side and 9 more normal ones per run, and replacing the 32-class flag with
  it raised referral by 5.4 points (`deploy_pipeline.py --root-flag`, `deployment/flag_variants.py`).

<sub>[↑ Contents](#contents)</sub>

## 7. Deployment

`deployment/deploy_pipeline.py` runs the whole chain from a radiograph to a tooth position or a referral, and scores it
against the labels (`--score`) or times it (`--time`). The deployed configuration:

- stage 1 in FP32 at 1024 px, with masks upsampled only inside each tooth's box (bit-identical to the original, `deployment/fast_masks.py`), and
  tooth contours traced only inside each mask's bounding region (identical contours on 22,334 masks from 895 non-test
  radiographs, `deployment/fast_contours_check.py`; adopted on 5 Dec 2026, `--no-fast-contours` restores the original);
- the 32-class tooth model in INT8 at 640 px, used only for the numbering flag;
- the U-Net with a slim decoder (decoder channels halved to 128 / 64 / 32 / 32, output head at half resolution, then
  upsampled; adopted on 18 Nov 2026) in OpenVINO INT8 (NNCF post-training quantization) as a cascade: run two folds,
  take their union if they agree (foramen IoU ≥ 0.5), otherwise run all five and vote; a direct three-class comparison
  replaces `argmax` (bit-identical);
- the four referral rules of section 6 (the gap flag added on 6 Dec 2026).

Five seeds on the test set: tooth position 91.6% (96.5% adjudicated; both against the original labels, a blinded
re-labelling of tooth position is in progress), 41.2% of sides referred, 90.4% of the answered sides
correct, 5.6% silent errors (2.9% adjudicated); without the gap flag 37.9%, 88.4% and 7.2%. The foramen hit rate is about 1 point below the full-precision five-fold ensemble (−1.3,
95% CI −3.1 to +0.2), while tooth position does not change. Against the same pipeline with the full decoder, the slim
decoder changes tooth position by +1.4 points (95% CI −0.2 to +3.2), the foramen hit rate by −0.3 points and the foramen
Dice by −0.004 (both CIs include 0), and lowers the canal Dice by 0.010 (95% CI 0.004–0.017); it was adopted for the
speed below.

![Latency per radiograph by configuration](docs/figures/deploy_latency.svg)

- Speed: about 0.42 s per radiograph on a laptop CPU (i5-13500H, 419 ms, p90 497 ms, 17 Dec 2026, over four rounds
  alternating with the previous configuration at 611 ms in the same session; 1.46× faster). The gain comes from one
  setting: after each operation the Intel OpenMP threads of PyTorch keep spinning for about 200 ms and compete with
  OpenVINO for the cores, so the pipeline sets `KMP_BLOCKTIME=0` before importing torch (stage 1 −102 ms, U-Net −74 ms;
  outputs bit-identical). Before that, the fast contours saved 32 ms in stage 1 (649 → 604 ms on 5 Dec), and the slim
  decoder 144 ms (811 → 667 ms in its own alternating session, 1.22× faster; p90 990 → 778 ms). With the full decoder,
  INT8 makes the U-Net 3.0× faster and the whole pipeline 2.3× faster. The GPU version (PyTorch, U-Net in FP16) also uses
  the slim decoder since 7 Dec 2026 (on the RTX 4050, 172 against 182 ms per radiograph with the full decoder, median of
  four alternating rounds; p90 204 vs 227 ms), and over five seeds its tooth position (+1.2 points), referral (−0.3) and
  hit rate (+0.7) stay within the pre-set limits. Since 16 Dec it copies only each mask's box back to the CPU, replays
  the U-Net as a CUDA Graph and uses the fast contours, all with bit-identical outputs: 131 ms per radiograph on the
  RTX 4050 (p90 152 ms; 166 ms without the fast contours in the same session) and 104.5 ms on an RTX 3090 (242 ms
  before these changes). With the slim decoder (before the fast contours), 46% of the CPU time was stage 1 and 39% the
  U-Net; a profile of stage 1 on the server CPU put 117 of its 163 ms in the YOLO model and 46 ms in post-processing,
  which the fast contours cut to 23 ms (`stage1/stage1_profile.py`). `KMP_BLOCKTIME=0` then saved more in stage 1, so in
  the deployed version the U-Net is again the larger share (stage 1 158 ms, 38%; U-Net 184 ms, 44%; 17 Dec).
- Running it as a service (`deployment/deploy_app.py`; same pipeline code and defaults, outputs bit-identical to
  `deploy_pipeline.py` in every run below): `watch` keeps the models loaded and processes radiographs as they appear in a
  folder. `--backend notorch` runs the CPU version without PyTorch or Ultralytics (`deployment/ov_yolo.py` reproduces the
  YOLO pre- and post-processing on OpenVINO, `deployment/torch_stub.py` stubs the imports; with `--upsample exact`):
  the same time per radiograph, half the memory (2.1 → 1.0 GB) and a cold start to the first result of 5.4 s instead of
  9.2 s (3.9 s with the OpenVINO compile cache). For a batch, `--pipeline` overlaps stage 1 of the next radiograph with
  stage 2 of the current one (−24% time per radiograph on the CPU, −17% on the RTX 4050), and `--workers K` runs K
  processes that share the GPU (RTX 4050, K = 2: −34%; RTX 3090, K = 4: 2.1× the throughput); both make each single
  radiograph slower, so they suit batch processing, not one radiograph at a time. These runs (18 Dec, four alternating
  rounds) divide the time for the whole batch by the number of radiographs; their absolute times (474 ms per radiograph
  on the CPU) are higher than the 419 ms measured with `--time`, and the cause is still being checked, so only the
  relative changes are given here.
- What did not make it in: INT8 for stage 1 costs 2–4.5 points of tooth position, and mixed precision, accuracy-aware
  quantization and distillation QAT did not fix that without keeping most blocks in FP32 (`stage1/stage1_int8.py`);
  stage 1 below 1024 px fails the same check (`stage1/stage_imgsz.py`); 2:4 sparse weights are not faster on the CPU
  (`hardware/sparse_cpu_bench.py`). A hybrid cascade that first runs two cheaper 384 px U-Nets matched the hit rate, Dice
  and tooth position over five seeds, but referred 1.5 points fewer sides with 0.6 points more silent errors and was only
  about 5% faster on the laptop (`--first-tag`, kept as an option); the slim decoder at 384 px lost 0.019 test foramen Dice
  (95% CI 0.005–0.036).
- Compute against accuracy: the cascade halves the compute of the five-fold ensemble at almost the same hit rate. Running
  25 models instead of 5 is no more accurate, so the ensemble is saturated (`analysis/policy_pareto.py`). A single
  ResNet18 U-Net at 384 px needs 1/12 of the ensemble's compute and finds 3.4 points fewer foramina (95% CI 1.0–5.9;
  `deployment/single_small_lcc.py`).

![Test hit rate against compute for four strategies](docs/figures/compute_tradeoff.svg)

- Robustness: under synthetic changes the U-Net is most sensitive to noise (σ = 5 grey levels: −8.9 points). A 3×3 median
  filter recovers most of it without hurting clean images, and is kept as an option (`--pre median3`) because the data
  has no such noise (`analysis/robust_stress.py`, `analysis/robust_defense.py`). Retraining with noise augmentation
  (seed 0) also removes the weakness (σ = 5 / 10: +10 / +35 points against the current INT8 model) without changing the
  clean hit rate, but is not better than the median filter (+2.9 points, 95% CI −2.2 to +7.9) and has a 0.02 lower foramen
  Dice on clean images, so it was not adopted (`analysis/robust_noiseaug.py`).
- The same 18 changes on the deployed slim decoder and on the accelerator candidate of section 8 (6 Dec 2026, five seeds,
  `analysis/robust_deploy.py`): neither drops more than the full decoder under any change (pre-set limit: an extra drop of
  at least 2 points with the 95% CI below 0), and both are more robust to noise (σ = 10: 47.4% full decoder, 60.1% slim,
  70.4% slim 1:4 fixed point). The median filter was checked again in the full deployed pipeline and still not made the
  default: it lowered tooth position by 1.8 points (95% CI −3.8 to −0.2) and the clean hit rate by 1.6 points.

![Hit rate under synthetic image changes, with and without a median filter](docs/figures/robustness.svg)
- Measuring latency on a laptop: wall-clock times of the same configuration varied by about ±25% between sessions, while
  rounds within a session agreed to 1–4%. The main cause was Windows power throttling (EcoQoS): a process started from a
  background window is moved to efficiency scheduling after a few minutes, and the 12-thread stage-1 model slows from about
  210 to 330 ms while the 4-thread U-Net does not change. The pipeline and the timing scripts therefore opt out of power
  throttling at start-up (`deployment/no_throttle.py`; `--allow-throttle` keeps the old behaviour), which also matters if
  the pipeline runs as a background service. Thread placement across the P- and E-cores adds a smaller variation (2–3%);
  pinning threads or restricting them to the P-cores is 12–14% slower on average, so OpenVINO's defaults are kept. All
  comparisons above are made within one session (`deployment/cpu_timing/`).

![Stage-1 latency against time spent in a background window](docs/figures/cpu_throttling.svg)

<sub>[↑ Contents](#contents)</sub>

## 8. Hardware

Rooflines and an analytical accelerator model place the U-Net in the compute-bound region once layers are fused, so an
INT8 accelerator gains most from doing fewer MACs.

![Roofline schematic with U-Net and YOLO26n](docs/figures/roofline.svg)

![Analytical accelerator model with DRAM, SRAM and PE array](docs/figures/accelerator_model.svg)

Measured per-layer roofline of the U-Net on an RTX 3090, and modeled latency across PE arrays and SRAM sizes:

![Measured per-layer roofline of the U-Net](docs/figures/roofline_unet.png)

- Folding the 46 BatchNorm layers into the convolutions raises the U-Net's intensity from 59.9 to 83.5 FLOP/byte and cuts
  the share of layer time spent in memory-bound layers from 40% to 19%; end-to-end latency on the RTX 3090 drops only from
  5.9 to 5.7 ms (median, two alternating runs each), because the convolutions already dominate (`hardware/roofline_profile.py --fuse`).
- The deployed CPU runtime already fuses everything: on the slim decoder (18 Dec 2026), OpenVINO folds BatchNorm, ReLU,
  the residual additions and the output quantization into each of the 45 convolutions, and convolutions take 90.7% of the
  INT8 time (interpolation 5.3%, concatenation 1.6%). Every block except the 7×7 stem runs at about the same speed
  (930–990 GMAC/s), so each block's share of time follows its share of multiply-accumulates. The slim decoder moved the
  cost into the encoder: the encoder now takes 72% of the time (layer 3 alone 25%), and the high-resolution end of the
  decoder (decoder 3 and the head) only 9%, against about 30% with the full decoder. Further speed-ups must come from
  fewer MACs, now mainly in the encoder, not from fusion (`deployment/unet_perf_count.py --tag`,
  `deployment/perf_count_layers.py --tag`).

![Share of MACs and of INT8 time per U-Net block](docs/figures/unet_layers.svg)

![Modeled latency by PE array and SRAM size](docs/figures/accelerator_latency.png)

- In the analytical model, 4-bit weights or activations barely change latency at the same number of PEs (the array is
  compute-bound), while 2:4 structured sparsity roughly halves it. For the deployed configuration (slim decoder, INT8
  cascade with 2.58 models per ROI on average, skip and residual feature maps tracked layer by layer), a 64×64 array with
  1 MB of SRAM takes 45 / 27 / 19 ms per ROI for dense / 2:4 / 1:4 INT8 at 12.8 GB/s and 68 / 60 / 53 ms at 4 GB/s; INT8
  with 2:4 uses 0.19× the energy of the five-fold main model in INT8. These are first-order estimates without area or
  index-selection cost (`hardware/accel_lowbit.py`, `hardware/accel_deploy.py --tiling v2`, `hardware/skip_traffic.py`).
- Cross-check against Timeloop and Sparseloop on four layers, with pass criteria set before each run: the model's first
  tiling never underestimated DRAM traffic, but it overestimated a layer whose weights nearly fill the SRAM by 82%. The
  corrected tiling is within 0.93–0.99× of Timeloop's minimum traffic on all four layers, also with the array held at full
  speed. For 2:4, weight traffic agrees within 3% and the cycle ratio (0.50) matches on two of three layers; on the third
  the model rounds 4.5 passes of the array up to 5, as the hardware has to. For 1:4 (6 Dec 2026, same criteria), weight
  traffic agrees within 6% on all three layers and the cycle ratio (0.25) matches on the two layers whose K/4 fills whole
  passes of the array; the first layer differs only by the same rounding (2.25 → 3 passes). Energy constants are not checked externally
  (`hardware/timeloop_check.py`, `hardware/timeloop_followup.py`, `hardware/tiling_v2_check.py`).
- Accuracy, as cross-validation hit rate against a pre-set margin of about 1 point: 4-bit activations fail; 2:4 sparsity
  works once the 32→3 output layer stays dense, and stacks with INT8 over five seeds (`hardware/qat_int4.py`,
  `hardware/sparse24.py`). The same holds for the deployed slim decoder (five seeds, paired against its dense INT8 QAT
  model, criterion set before training: hit rate ≥ −1 point and mf Dice ≥ −0.01): 2:4 + INT8 changes the cross-validation
  hit rate by +0.89 points (95% CI +0.24 to +1.58) and 1:4 + INT8 by +0.29 (−0.50 to +1.06), with mf Dice within 0.003;
  1:4 lowers canal Dice by 0.005 (p = 0.003), which is outside the criterion (`hardware/qat_fx.py`, `hardware/nm_followup.py`,
  `hardware/slim_eval.py`).
- Hardware cost under the accuracy table (`hardware/hw_candidates.py`; energy relative to the full-decoder cascade in INT8):
  single models are cheapest (0.10–0.39) but lose 2.6–3.5 test points, so the cascade stays. The slim cascade with INT8 1:4
  uses 0.30 of the energy and 19.2 ms per ROI at 12.8 GB/s (2:4: 0.40, 26.9 ms); at 4 GB/s even the dense slim cascade
  (68 ms) beats the full-decoder cascade with 1:4 (93 ms), because the full decoder is bandwidth-bound there. **The accelerator
  candidate is the slim cascade with INT8 1:4 sparsity** (since 2 Dec 2026; 2:4 is the conservative fallback).
- On-chip input bandwidth: if the input buffer can only be read at the dense width, 2:4 gives 1.08× instead of 1.68×;
  doubling the read width recovers all of it, and 1:4 needs four times the width, so the input buffer is banked 4/N
  ways (`hardware/accel_onchip_bw.py`).
- Two other compression routes were checked on the slim decoder and not taken (5 Dec 2026). Low-rank factorization
  (SVD of each convolution, five folds) keeps 0.87 of the MACs at 95% of the weight energy, and at the same compression
  its weight error is larger than N:M sparsity's (0.47 vs 0.35 at one half, 0.67 vs 0.59 at one quarter;
  `hardware/lowrank_svd.py`). Skipping all-zero activation tiles is not worth hardware either: 55.9% of convolution
  inputs are zero element by element, but only 0.20% of 8×8×16 tiles are all zero, and none in the decoder
  (559 cross-validation ROIs, `hardware/zero_tiles.py`).

![Hit rate change for low-bit and sparse U-Nets](docs/figures/low_bit.svg)

- Fixed-point arithmetic for the RTL: a 16-bit requantization multiplier is enough; biases need 8 extra fractional bits in
  the accumulator, and residual additions should align both inputs and round once. With these the fixed-point model matches
  the integer model (five seeds: hit +0.04 points, mf Dice −0.0003; `hardware/fx_diag.py`, `hardware/fx_seeds.py`).
  The same spec, unchanged, also holds on the accelerator candidate (slim decoder, INT8 1:4): against the 1:4 integer
  model over five seeds, CV hit +0.11 points (95% CI −0.14 to +0.36) and CV mf Dice −0.0003 (CI −0.0015 to +0.0009),
  with the pre-set criterion from the first check (`DENTAL_UNET_TAG=r34_imagenet_aug_slimhalf`, `--kind nm14`).
- The accelerator path in the full pipeline (6 Dec 2026): with stage 2 replaced by the slim 1:4 INT8 model in RTL fixed
  point and everything else as deployed, five seeds paired with the deployed CPU version on the test set changed tooth
  position by +0.19 points (95% CI −0.99 to +1.52), the referral rate by −0.3 points (37.6% vs 37.9%) and the foramen hit
  rate by +1.0 point (−0.6 to +2.8), within the pre-set limits (−1, ±1, −1 points); silent errors were 7.3% vs 7.2%
  (`deployment/deploy_pipeline.py --score --accel nm14_rtl`).

<sub>[↑ Contents](#contents)</sub>

## Main scripts

| Script | Purpose |
| --- | --- |
| `stage1/fdi_cropped.py` | Stage 1: tooth segmentation, filtering, FDI numbering, ROI cropping |
| `stage2/kfold_pano.py`, `data/find_same_patient_cv.py` | Stage 2 model comparison: grouped 5-fold split, U-Net and six YOLO models, evaluation; same-patient check across folds |
| `stage2/kfold_unet_variants.py` | U-Net model (`ResNetUNet`), configurations, training and inference |
| `analysis/paper_metrics.py` | Metrics: Dice, hit rate, cross-validation and test-set evaluation |
| `stage2/mf_postproc.py` | Keep the largest connected foramen region (lcc, standard pipeline) |
| `analysis/pano_stats.py`, `analysis/seed_bootstrap.py`, `analysis/hit_threshold.py` | Paired tests, patient-level bootstrap across seeds, hit-threshold sensitivity |
| `analysis/pano_visibility.py`, `analysis/pano_uncertainty.py`, `analysis/uncertainty_ci.py` | Visibility-stratified results; model disagreement as an uncertainty score, with confidence intervals |
| `analysis/lit_compare.py`, `analysis/conformal_refer.py` | Risk–coverage area and comparison with exclusion-based studies; referral thresholds calibrated with conformal risk control |
| `stage2/tooth_prior.py`, `stage2/arch_prior_eval.py` | Stage-1 tooth masks drawn back onto the ROIs as extra inputs; evaluation of the hybrid-encoder, tooth-input and heatmap variants (none adopted) |
| `stage2/ssl_pretrain.py`, `stage2/nnunet_run.py` | Masked-reconstruction pretraining on unlabeled ROIs; nnU-Net v2 baseline on our folds (neither adopted) |
| `stage2/quality_errors.py`, `stage2/quality_methods.py`, `stage2/quality_train_eval.py`, `stage2/quality_gate.py`, `stage2/visible_headroom.py` | Error analysis by image quality; inference- and training-side fixes, a visibility classifier and a classical detector (none adopted) |
| `stage1/stage1_eval.py`, `stage1/stage1_failures.py`, `analysis/e2e_eval.py`, `analysis/e2e_seeds.py` | Stage-1 validation and the end-to-end comparison with manual ROIs |
| `position/mf_position.py`, `position/mf_position_eval.py`, `position/position_server.py` | Tooth-position rule, its evaluation, and a browser labeling tool (also for abnormal-dentition and blind relabeling) |
| `position/mf_axis_v2.py` | Comparison of the current tooth-axis lines (each premolar's own root axis, the first molar's two root axes averaged) with the earlier version |
| `position/position_report.py`, `position/position_seeds.py`, `position/position_reports.py` | Tooth-position report with confidence intervals; five seeds and hardware variants; reports for the relabeling and review tools |
| `position/fdi_flag.py`, `position/side_count_flag.py`, `position/gap_flag.py`, `position/flag_patterns.py`, `position/bidir_count.py`, `position/root_count.py`, `position/root_equiv.py` | Flags for missing teeth or wrong FDI numbering: agreement of two numberings, left/right tooth count, inter-tooth gap ratio (adopted 6 Dec 2026), crown-width and root-count anchors for the first molar (not adopted); flag patterns |
| `position/position_referral.py`, `position/referral_combo.py` | Referral over all sides: disagreement, boundary margin, mirrored-image flag |
| `position/cascade_position.py`, `position/position_improve.py`, `position/mf_position_sensitivity.py` | Tooth position with the cascade's outputs; centroid and width corrections; sensitivity near the rule's boundaries |
| `position/midline_rule.py`, `position/midline_teeth32.py`, `position/midline_overlays.py`, `position/midline_review_server.py`, `position/position_rules.py` | Midline rule: exploratory version, label-free checks, and the fixed definition with its boundary-margin threshold |
| `stage1/stage1_lines_robust.py`, `stage1/lines_breakdown.py`, `stage1/stage1_flag_robust.py`, `stage1/flipflag_compare.py` | Stability of stage-1 tooth-axis lines under image changes; mirrored-image flag |
| `stage1/stage1_int8.py`, `stage1/stage_imgsz.py`, `stage1/yolo_int8_export.py`, `stage1/stage1_split.py` | INT8 and lower resolution for the tooth models; stage-1 time breakdown |
| `stage1/teeth32_adapt.py` | Self-training of the 32-class tooth model on unlabeled radiographs |
| `deployment/deploy_pipeline.py`, `deployment/fast_masks.py`, `deployment/score_from_csv.py`, `deployment/flag_variants.py` | Deployed pipeline: scoring, timing, CPU (OpenVINO) and GPU (PyTorch) versions |
| `deployment/deploy_app.py`, `deployment/ov_yolo.py`, `deployment/torch_stub.py` | Running the deployed pipeline as a resident service, without PyTorch on the CPU, overlapped (`--pipeline`) or in several processes (`--workers`) |
| `deployment/fast_contours_check.py`, `stage1/stage1_profile.py` | Point-by-point check of the fast tooth contours against the original; stage-1 profile |
| `deployment/bottleneck.py`, `deployment/unet_call_split.py`, `deployment/unet_int8_bench.py`, `deployment/pipeline_timing.py` | Where accuracy and time are lost; U-Net call breakdown; INT8 against FP32 |
| `deployment/int8_quant.py`, `deployment/int8_ensemble.py`, `deployment/cascade_infer.py`, `deployment/single_small_lcc.py`, `deployment/distill_ensemble.py` | INT8 quantization, the cascade, a small single model, ensemble distillation |
| `deployment/unet_perf_count.py`, `deployment/perf_count_layers.py` | OpenVINO per-node CPU profile of the U-Net (fusion check) and its mapping back to layers, MACs and INT8 / FP32 speed |
| `deployment/no_throttle.py`, `deployment/timing_env.py`, `deployment/cpu_timing/` | Opting out of Windows power throttling; logging memory, page file and power mode around each timing run; sustained-load, core-scheduling and background-throttling benchmarks for laptop latency (PowerShell + Python) |
| `analysis/policy_pareto.py`, `analysis/robust_stress.py`, `analysis/robust_remedy.py`, `analysis/robust_defense.py`, `analysis/robust_noiseaug.py`, `analysis/robust_deploy.py` | Compute against accuracy; synthetic stress tests, inference-time defenses and noise-augmented retraining |
| `hardware/roofline_profile.py`, `hardware/roofline_workload.py`, `hardware/accel_model.py`, `hardware/accel_explore.py`, `hardware/accel_lowbit.py` | Rooflines, workload characterization and the analytical accelerator model, including bit width and 2:4 sparsity |
| `hardware/accel_deploy.py`, `hardware/skip_traffic.py` | The accelerator model on the deployed configuration, with skip and residual feature maps tracked per layer |
| `hardware/timeloop_check.py`, `hardware/timeloop_followup.py`, `hardware/tiling_v2_check.py` | Cross-check of the accelerator model against Timeloop and Sparseloop (dense, full-speed and 2:4), and of the corrected tiling |
| `hardware/qat_fx.py`, `hardware/qat_int4.py`, `hardware/sparse24.py`, `hardware/sparse_int8_verify.py`, `hardware/fx_diag.py`, `hardware/fx_seeds.py` | Quantization-aware training (INT8, 4-bit), 2:4 sparsity, integer and fixed-point verification |
| `hardware/nm_sensitivity.py`, `hardware/nm_followup.py`, `hardware/slim_eval.py` | N:M (2:4, 1:4) pruning, fine-tuning and INT8 QAT, also for the slim decoder; its paired five-seed evaluation |
| `hardware/hw_candidates.py`, `hardware/accel_onchip_bw.py` | Hardware cost of architecture × cascade × number format under the accuracy table; on-chip input read width for N:M |
| `hardware/lowrank_svd.py`, `hardware/zero_tiles.py` | Low-rank factorization and all-zero activation tiles as alternatives to N:M sparsity (neither adopted) |
| `stage2/unet_tta.py`, `stage2/pseudo_label.py`, `stage2/kfold_pseudo.py` | Flip test-time augmentation and semi-supervised training, neither adopted |
| `analysis/unlabeled_pool.py`, `analysis/unlabeled_predict.py`, `analysis/unlabeled_shift.py` | Distribution check on unlabeled ROIs |
| `stage1/fdi_tufts.py`, `stage1/tufts_teeth.py`, `stage1/teeth32_compare.py`, `analysis/tufts_eval.py`, `analysis/tufts_proxy.py`, `analysis/tufts_mf_eval.py` | Experiments on the external Tufts Dental Database; the data is not included |

## Layout

| Folder | Contents |
| --- | --- |
| `data/` | Dataset conversion, preprocessing, label and duplicate checks, the visibility grading tools |
| `stage1/` | Tooth segmentation, FDI numbering, ROI cropping, their evaluation and robustness |
| `stage2/` | Mental foramen and canal segmentation: splits, training, inference, post-processing, error analysis |
| `position/` | Tooth-position rule, flags, referral, their evaluation and the labeling tools |
| `analysis/` | Metrics, statistics, stratified analyses, stress tests and the results workbook |
| `deployment/` | The deployed pipeline, quantization, cascade, latency and CPU-timing tools |
| `hardware/` | Rooflines, the accelerator model, low-bit and sparse training, fixed-point verification |
| `docs/` | `make_figures.py` and the figures; figures hold aggregate results and diagrams only, with no radiographs or annotations |

Run scripts as modules from the repository root, for example `python -m stage2.kfold_pano`. Data paths point to a
`datasets/` folder that is not part of this repository. Scripts from earlier stages are kept when they back a reported result.

Environment: training on a server with Python 3.10; deployment and timing on a laptop with Python 3.13. Both use
PyTorch 2.9.1 and Ultralytics 8.4.174; the CPU deployment uses OpenVINO 2026.4 with NNCF 3.4.

## Credits

Research with the Biomedical/Multimedia IC and System Design Lab, Chung Yuan Christian University (advisor:
Prof. Shih-Lun Chen), and dentists at Linkou Chang Gung Memorial Hospital. Many of the evaluation, statistics and
performance-analysis scripts were written with the help of an AI assistant (Claude).
