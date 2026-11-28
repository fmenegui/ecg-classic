# Kaggle "PhysioNet - Digitization of ECG Images": what the top solutions did
## 1st (outrunner et al., 22.98 public / 22.75 private single; ensemble 10)
- uses hengck23 public rectification (stage0 rotation+homography, stage1 44x57 grid point remap)
- direct regression of 4 rows x 20000 values from rectified grayscale + coord channels, huge input 5056x1280, SmoothL1
- scipy.signal.resample vs linear: 23.83 vs 22.18 (1 image); remap from high-res vs low-res: 23.83 vs 21.27
- Einthoven blending +0.06, TTA +0.07; blank synthetic images, moire, flare
- grid point subpixel by weighted average of feature map, surface fitting outliers
- scan 0003 grid-signal offset differs from 0001
## 2nd (Someya, 23.27 private)
- hengck23 stage0/1 unchanged; replace Kaggle signals by PTB-XL 500 Hz originals (match by correlation): 21.67 -> 22.49 single fold
- metric: mean SNR in LINEAR domain then dB -> push medium/easy images
- SPARSE mask: <=2 px per column, weight split by fractional y; decode weighted mean per column; dense masks had low reconstruction SNR
- mask width 5600 for 5000 samples (no resampling); BCE pos_weight 20
- 2.5D series model: 4 rows (crop +-3 mV around 0 mV) shared encoder, fused features (conv2d) -> shares phase/amplitude across leads; recovers masked regions
- scipy.signal.resample best; hflip TTA
## 3rd (Tang)
- params at low res, image warp at high res (original image) -> big gain
- label = 1-px line of the SIGNAL (not ink); gaussian soft label did not help; overfit to thin lines
- mask reconstruction ceiling: width 2200 -> 24.2 dB, width 4400 (height same) -> 31.2 dB: horizontal resolution limits SNR
- subpixel: parabolic interpolation around argmax beats top-K centroid
- ConvNeXtV2 > HRNet > EffNetV2; signal-level ensemble; heavy aug incl ElasticTransform (rectification residuals)
- lead II fusion with rhythm strip; Einthoven correction (II weight 2); TTA flips
## 4th (tomoon33, 22.69 private)
- stage1 sliding 704 window multitask: grid intersection heatmap + layout seg (separators, calibration pulses) -> orientation from layout
- stage2 line index per pixel (55/43 classes), majority vote near intersection
- rectify with grid_sample to fixed 1700x2200 (template); split width in 4 segments (3 short + rhythm stacked) -> model uses rows above/below to fill gaps
- regression model: asymmetric decoder (only horizontal upsampling after 1/8), vertical GAP + 1D conv; aux seg head; SNR-based loss
- external: PTB-XL and CODE-15% rendered with ecg-image-kit
- FCMAE self-supervised pretraining on ECG images; ~1000 manually corrected annotations
- weighted MEDIAN ensemble (robust to spikes)
## 6th (AnnieGo, ~22.4)
- hengck23 baseline stage 2 replaced by direct regression: per-row softmax over y (soft-argmax, temperature 0.5) -> y -> mV with known zero line and mm/mV
- FFT resample (scipy.signal.resample) >> linear; intermediate length 10250 > 5120 > 2560 (2560 -> 21.36, 5120 -> 22.20)
- 24x RTX3090 for 10 h (!)
## 7th (Bartley + Harshit, 22.48 private) - the least template-bound
- NO grid rectification: rotation classifier (0/90/180/270) -> lead detection boxes + 13-class lead segmentation (trained on modified ecg-image-kit: PTB-XL + DTD textures backgrounds, shadows) -> crop per lead
- digitization input 5 channels: RGB + target-lead probability + max prob of other leads (overlap robustness); 1D unet decoder on pooled encoder features
- SNR loss with learned/optimal vertical shift; heavy aug (color, distortion, rotation, flips, thin dropout as pen marks, ECG text)
- ViT (dinov3 small) patch->pixel 1D output; progressive width 896 -> 3584
- OOD detector (ArcFace embeddings) to gate specialist models: +0.4
- Muon optimizer clearly better
- 100 validation samples enough for CV/LB correlation
- lead detection trained only on 3x4+1R; 6x2 needs fine-tuning (not generic in layout)
## hengck23 "from 0.16 to 0.20" (16th; author of the public rectification everyone used)
- resolution x2 helps; resolution limited by alignment; simulation: <1 px alignment error -> ~21 dB
- rectification had 1-2 px (up to 5) error; subpixel corner/line heuristics; only need to rectify cells containing signal (move corners to nearest reference grid, barycentric per quad)
- periodicity of ECG to fill occlusions/dirt (+3 dB local, +0.5 LB); host (Clifford): also reconstruct from simultaneous leads; combine and check agreement
- 0001 benefits most from mask at high res; others limited by rectification error -> refine target masks by nudging
- private set harder than public; robust > tuned heuristics
## hengck23 "design winning solution"
- GT label must be subpixel: draw 1px antialiased line on big canvas, INTER_AREA down; post-processing from truth mask -> signal must reach ~25 dB
- coarse-to-fine; flip TTA averages pixel drift; train with infinite synthetic data with occlusion
- truth itself is imperfect (1 px shift): iterate "model, better truth = learn(data, truth)"
- stretch input horizontally for sharp peaks -> better SNR
- shortcut idea (GENERIC): per-pixel UV map = predict mV and seconds for each pixel directly (no unwarping), needs lots of data
- Open-ECG-Digitizer (Ahus-AIM, Stenhede; arXiv 2510.19590): open U-Net weights, 4 classes background/text/signal/grid
- "II appears twice" (rhythm strip + short lead): fuse
## 13th (21.46): E2E seg -> differentiable centroid -> 1D ResUNet refinement, L1+SNR; hflip aug +0.6 dB; resampling ensemble (fir, polyphase, linear); BiLSTM worse than 1D ResUNet
## 14th (21.37): HRNet-W48, CoordConv, high res 1696x4352 (+3 dB, biggest); BCE pos_weight 10 beat MSE/SNR losses; segment-type-specific aug (moire, water stains, folds, mold); Einthoven alpha 0.33
- hengck23: direct regression tolerates misalignment (crooked lines are cues)
## Host (Sameni): zero out leads you suspect are wrong (0 dB beats negative); linear-phase resampling same for all leads; diagnose outliers; QRS first, then low-power segments; overlaps are the main bottleneck of open models

## Metric note (checked on the competition's Evaluation page, 16/11/2026)

"The competition score is the average of these individual ECG SNRs, converted to decibel scale": the per-image SNR is averaged in the LINEAR domain, then converted to dB. Our reports averaged dB per image. On the local 135-image set (15 records x 9 captures) the classical reader is **14.70 dB as a mean of dB but 18.77 dB on the Kaggle scale** (network-only ink model: 12.16 / 17.22). `eval_snr.py` now prints both.

## What it means for ecgdig (generic: no template)

1. **Read the signal, not the ink.** 2nd/3rd place train on a sparse 1-2 px label of the signal height per column (sub-pixel by splitting the weight), decoded by weighted centroid or parabolic peak; dense ink masks cap the reconstruction SNR. The row network should predict this (it is template-free: it lives in a row strip).
2. **Horizontal resolution and resampling.** Width 2200 -> 24.2 dB, 4400 -> 31.2 dB reconstruction ceiling; FFT resampling (scipy.signal.resample) beats linear by up to ~1.6 dB; warp from the original high-resolution image, never from a downscaled one.
3. **Geometry precision.** Sub-pixel grid alignment is worth several dB (< 1 px error ~ 21 dB). Generic route: predict local grid phase (UV map: mV and seconds per pixel) instead of template line indices.
4. **Use the other leads.** 2.5D models sharing the 4 rows, Einthoven/Goldberger blending (+0.06), lead II short + rhythm fusion, ECG periodicity to fill occlusions (+0.5 LB).
5. **Zero a lead you do not trust** (0 dB beats a negative SNR), as the host suggests; our per-lead quality score can drive it.
6. Training details that paid off: hflip aug/TTA (+0.3-0.6), median ensembles, Muon optimizer, EMA, PTB-XL/CODE-15% renders via ecg-image-kit, original 500 Hz PTB-XL signals as labels (+0.8).


# Second pass (Nov 28, 2026): every write-up on the leaderboard (1st-15th, 17th, 21st, 24th, 26th, 27th)

## 5th (dangnh0611, 22.63 private) — code github.com/dangnh0611/kaggle_ecg_digitization
- keypoints: UNet at 2048x2048, stride-1 heatmap: 1 channel all 2365 grid points (BCE) + 57 named keypoints (JSD per channel), then DSNT MSE finetune for subpixel
- pseudo labels from a dense matcher (MINIMA-RoMa) vs the 0001 image, 1 round of 5-fold OOF denoising
- registration: RANSAC homography from named points; Hungarian matching with gating; iterate with LOCAL homographies from nearby matches; fill missed points by interpolation
- crop: per-cell homography from K=16 nearby keypoints beats global H and 4-point per cell; cv2 LANCZOS4 warping
- signal: column-wise 1D Gaussian heatmap (sigma 2 px, ADAPTIVE sigma larger where the local slope is steep), decode expectation; column-wise JSD loss (JSD > CE >> BCE); "nearly lossless" codec
- crop slightly wider left/right so rectification errors do not cut the waveform
- dual encoder UNet: VGG19 (no BN, stride 1/2/4 fine features) + CoaT/ConvNeXt-L coarse; 6 decoder blocks; input 1024 >> 512 (input resolution, not output, matters)
- BLANK TEMPLATE as extra input channel (grid/pulses/ticks without waveform, aligned to the label) -> model learns alignment
- key aug: jitter grid keypoints by N(0, 0.4 px) before rectifying (mimics detector error); colour/affine aug little gain
- heatmap range limit [-3.2, 3.2] mV at 512 rows; a "tall" model refines near the limits
- ensemble 2 models 0.7/0.3; lead II first-quarter fusion 0.5/0.5
## 8th (Imanishi + James Day + Liu, 22.03 private; 3 independent pipelines, weighted ensemble +0.6 dB)
- **CoordLoss** (Liu, Imanishi): per column softmax over y (temperature T), cross-entropy against a GT-centred local Gaussian (±R window): **+1 dB** over BCE segmentation alone; separate seg head (dice+BCE, used for masking) and coord head
- single-step warp of the ORIGINAL image with F.grid_sample from stage0+stage1 (no double resampling); stage2 input 1632 x 4480 (wide)
- low-confidence columns -> linear interpolation instead of 0 mV; y-clustering to stop lead-label confusion; savgol filter with window by length
- James: DINOv2-base heatmaps at 2x native width input and 4x output (ConvTranspose before head): **~+4.1 dB** vs native; 1-px sharp GT lines (no blur) for the signal, Gaussian blobs only for keypoints
- trained on rectifications from an OLDER, less accurate preprocessor: rectification error as augmentation (better than accurate rectification)
- non-affine warp correction in preprocessing HURT him (the network learns to undo residual warping)
- TTA: flipped orientation models +0.28 dB; 2 models/orientation +0.18; 2 rectifiers +0.13; average logits (not signals) +0.02; TTA before rectification did not help
- heatmap -> signal: top-k softmax (k 5-10) expectation **+0.28 dB vs argmax**; confidence interval (top-k span) > 0.4 mV -> drop sample and interpolate: +0.13 dB
- right-edge artifacts: last 2 samples replaced (+0.05); top-hat transform to sharpen rounded peaks (+0.04)
- Einthoven blending only AFTER aligning I and III to II in time (otherwise harmful): +0.05; aVR+aVL+aVF blending helped CV but not LB
- II short vs rhythm: align then 44/56 weighted (+0.01)
- synthetic pretraining on 17K ecg-image-kit PTB-XL renders (+0.17 dB for 2 GPU-days); more data did not help keypoints beyond ~17K
- ensembles: align signals in time (metric's own alignment) before averaging
- linear resampling beat cubic/akima/PCHIP for him (others found FFT best)
## 9th (kashiwaba, 21.92 private)
- coarse alignment by feature matching to a template (ALIKED + LightGlue, RANSAC homography), rotation chosen by the most matches over 0/90/180/270
- grid points UNet (ResNeSt-14d) trained on ~22K synthetic only (enough after coarse alignment); moiré removal (UHDM) before grid detection on screen photos
- precise alignment: Hungarian match of detected to ideal grid points from low-distortion seeds, BFS expansion to neighbours, piecewise affine
- signal module: decoder features upsampled 6x along time, + target fs + lead type features, conv along W -> y logits per column; TWO soft expectations (top- and bottom-biased) with a learned gate per x (handles the two-sided ambiguity of steep segments)
- 3-class seg aux: background / target lead / other leads (overlap)
- input: per-lead crop 600x491 + x,y positional channels; long II split in 4
- loss: SNR loss on the waveform (main) + L1 + seg Dice/CE
- 3 stages: synthetic pretrain (+1.0 dB; aug incl. grid jitter up to 1 px via piecewise affine, dirt patches, creases, segment dropout, flips, GT resampled to random fs) -> competition data -> type-specific finetune (+0.2)
- TTA: 4 flips (LR, UD, both) +0.15-0.2 dB
## 10th (Giba)
- YOLOv12 keypoints (22) -> homography to the 0001 template (rotation + scale), trained on 977 type-0001 images with heavy aug
- rectification: multilabel UNet that NUMBERS every grid line (54 vertical + 42 horizontal) -> map every pixel to its undistorted place: 18 -> 21 dB on LB over 2-channel lines + intersections + Delaunay
- signal: 16 segment crops 640x984, UNet mask, vertical argmax
## 11th
- grid points refined iteratively by the equal-spacing prior in x and y (+0.35 dB on types with small local distortion)
- SNR loss **+1.6 dB**; ConvNeXt-L over ResNet34 +0.6; multi-scale inputs (2200x1700, 6600x1700, 4400x3400) + multi-model ensemble
- did NOT work: lots of generated data, CycleGAN style transfer, Einthoven/Goldberger correction (SNR fell)
## 12th (pondelion, 21.57 private; competition data only)
- OCR for orientation; paper region by OpenCV; 17 keypoints (manually annotated 350-700 images, iterative pseudo labels), Delaunay warp to the template at 2x
- signal model trained jointly: UNet seg -> LEARNABLE WARP FIELD (second decoder, smoothness loss) applied to the mask by grid_sample -> 1D CNN regression head -> LEARNABLE RESAMPLER (1D grid sample): resampling phase shifts cost up to 1.4 dB (trim/pad one point: 21.49 -> 20.1)
- per-lead crop + features of the rows above and below (signal crossing into neighbours); GT mask height 3x the lead row
- aug only on the image (not on the GT mask): the warp module learns to undo the distortion; noisy keypoints for cropping, extra right-edge noise, random fs
- losses Dice + BCE + SNR + warp smoothness; rot90 TTA
## 15th (arunodhayan + fatliuyun) — github.com/arunodhayan/physionetv1-kaggle
- warp fix: dense map with align_corners=True and (W-1, H-1) normalisation so the last columns are not lost (waveform endpoints)
- full-image and half-width-crop training (local detail), combined at inference; ResNet18/34 encoders
- post-processing for missing samples: beat-phase-aware imputation (same phase offset from the nearest R peak in other beats), robust multi-lead R-peak detection (Pan-Tompkins energy fused across leads), and a learned TCN + Fourier + BiLSTM that fills ONLY missing regions (observed samples untouched)
## 17th (maxchen303, single model, 16 GB GPU)
- homography by SIFT + RANSAC to a masked template (header text helps), no ML
- grid points: seg model with sliding window at full resolution, weighted local probabilities for subpixel; line-mask channel to drop false grid points near the trace; labels from 0001 only with strong aug
- line seg GT from a modified ecg-image-kit plot with intensity-based probability (anti-aliasing), 512 windows
- signal: a regression model on the predicted MASK (not the image): vertical conv collapses height -> CNN + Transformer with RoPE along time -> pixel shuffle x2 width -> 256-bin heatmap + soft-argmax; MSE on y + SNR loss
- pretrained on GT masks rendered from PTB-XL (30 dB on GT masks), finetuned on predicted masks (25-26 dB local, limited by mask quality)
## 21st (David List)
- grid point REFINEMENT cascade: two 5-layer heatmap CNNs on 31x31 patches (dilated), first trained with ±5 px shifts, second ±2 px -> mean error 0.146 px; finetuned on 800 hand-labelled points
- rectify the high-res (2400x1920) image with refined points; signal extraction at 1x2 (twice the width) beats 2x2, 1x4, 1x8
- soft (two-pixel split) labels; decode by weighted average in a ±100 px window around the argmax (better QRS peaks); 10-seed ensemble
- training on ROUGHER rectifications (no refinement) worked better: grid jitter acts as augmentation
## 24th (19.6 private)
- per-row crop ±250 px around the baseline, per-column y regression (height attention softmax -> 1D head)
- **cross-row refiner**: guide channel (Gaussian of the first prediction, σ 15 px) + RGB, cross-row transformer blocks over the 4 rows, small residual corrections (tanh × 0.1): "implicitly learns Einthoven, catches inter-row inconsistencies" (+0.4 LB); BiLSTM variant for long-range time; ensemble of the two
- loss L1 + 0.2 SNR + 0.1 gradient; Savitzky-Golay; Einthoven α 0.25
## 26th
- grid line index: 3x3 window vote; missing grid points filled along direction vectors; SWA of top-3 checkpoints
- stage 2 in two phases: segmentation on 20K synthetic + official, then a DIFFERENTIABLE SOFT-ARGMAX after the seg head, signal L1 + L2 loss in mV against the GT signal (biggest gain); ensemble at the logit level before the same soft-argmax
## 27th (19.59 private; pre/post-processing on public models)
- **dual path**: run rectification with and without preprocessing, keep the better by stage-1 quality metrics (+0.3 dB); gated, type-aware mild preprocessing (illumination/contrast gates, CLAHE, grey-world, bilateral) +0.3
- pixel -> series: parabolic sub-pixel around argmax, low-confidence columns -> NaN + interpolation (no flat baseline fill), confidence-aware despike, SavGol: **+1.3 dB** over the baseline decoder
- **learned 1D refiner after extraction** (1D U-Net++ trained on extracted signal -> GT; per sampling length; fold ensemble): **+0.4 to +0.6 dB**
- GT masks: thinner lines better; regenerated masks capped at 24-28 dB on clean pages
## 1st (re-read)
- blending gated: Einthoven only when mean|II-I-III| < 0.01 mV (and Goldberger likewise): weights I 0.6, II 0.3, III 0.6; aV* 0.5; II short:long 1.35:1
- TTA: gamma 0.9/1.0/1.1 + crop/resize of the stage-1 input (+0.07); Einthoven +0.06
- tried predicting every pixel's original coordinate then inverse remap ("UV"): good but not competitive with grid remap + direct regression
- crossing leads (V3 over II) handled by direct regression from the whole page
## Code
- 2nd github.com/someya-takashi/physionet-image-digitization ; 3rd github.com/tanghaozhe/physionet-ecg-image-digitization-3rd-place ; 4th github.com/uchiyama33/physionet_4th_place ; 5th github.com/dangnh0611/kaggle_ecg_digitization ; 6th github.com/GWwangshuo/Kaggle-2025-PhysioNet ; 7th github.com/brendanartley/PhysioNet-Competition ; 15th github.com/arunodhayan/physionetv1-kaggle ; hengck23 baseline kaggle.com/code/hengck23/demo-submission


## What the second pass adds for ecgdig (ranked by evidence and cost)

1. **Column-wise distribution loss on the row network.** Ours: sparse label + BCE, centroid decode. Theirs: softmax over y per
   column with a GT-centred Gaussian target, cross-entropy or JSD (8th: **+1 dB** over BCE; 5th: JSD > CE >> BCE, adaptive
   sigma on steep segments), decoded by expectation / top-k softmax (8th: +0.28 dB over argmax), plus a signal-level loss through a
   differentiable soft-argmax (26th: biggest gain; 11th: SNR loss +1.6 dB; 9th, 12th, 24th: SNR loss). Template-free: lives in our
   row strips.
2. **Train on imperfect rectification.** Jitter the geometry when cutting training strips (5th: grid points ±0.4 px; 9th: ±1 px;
   12th: noisy keypoints) or use older/rougher rectifications (8th, 21st: better than accurate ones).
3. **Flip TTA** (8th +0.28, 9th +0.15-0.2, 2nd, 3rd, 13th): the strip read flipped left-right and averaged; cancels directional
   pixel bias (our constant ~0.2-sample lag on ecg-image-kit pages).
4. **Learned 1D refiner after extraction** (27th: +0.4-0.6 dB; 24th: cross-row transformer on the 4 rows, learns Einthoven,
   +0.4; 15th: fills only missing samples, beat-phase imputation). This is the post-correction network.
5. **Align before blending** (8th: Einthoven only after aligning I/III to II, otherwise harmful; 1st: blend only when the
   closure already holds; 11th: unconditional correction lowered the score). Matches our row-registration finding.
6. **Decoding details**: low-confidence columns -> NaN + interpolation, not a flat baseline (8th, 27th: part of +1.3 dB);
   confidence interval > 0.4 mV -> drop (8th +0.13); last samples of a segment are unreliable (8th); top-hat sharpening of
   rounded peaks (8th +0.04).
7. **Resolution along time**: 2x input / 4x output width (8th: ~+4 dB vs native), 1x2 > 2x2/1x4 (21st), 6x time upsampling in
   the head (9th). We are at 2x (20 px/mm): 4x output in the head is the next step.
8. **Resampling**: phase-exact resampling matters (12th: one-sample trim cost 1.4 dB; learnable resampler).
9. **Dual path preprocessing** (27th: run with and without enhancement, keep the better by a quality score, +0.3; we do this for
   restoration and the page network).
10. Not for us (template): keypoint/grid-index registration to the Kaggle sheet (2nd-5th, 9th, 10th, 12th, 17th), type
    classifiers keyed to the 12 Kaggle capture types.
