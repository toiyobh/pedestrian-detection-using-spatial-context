# Spatial context for pedestrian crossing-intention prediction

Does knowing **where a pedestrian stands** (on the road or the sidewalk, how far from the curb, how far from the car) help a Transformer predict whether they will cross, beyond what their bounding-box motion already tells it?

This repository is the *spatial context* extension of the 18-794 course project on pedestrian intention detection. It contains the code, run scripts and results; **it does not contain any dataset files** (see [Data](#data)).

![Method](docs/slide_method.png)

## Results at a glance

Pedestrian-level ROC-AUC **before the decision point**: 3-seed ensemble, scores rank-normalised within each test split, with a paired, class-stratified bootstrap over pedestrians (2,000 resamples) for the change against the box-only baseline.

| Model | JAAD (38 Stay / 207 Cross) | PIE (363 Stay / 196 Cross) |
|---|---|---|
| Box only (baseline) | 0.730 | 0.820 |
| + road/sidewalk + curb distance | 0.777 (+0.047, 95% CI −0.014 to +0.117) | 0.832 (+0.012, n.s.) |
| + depth (distance to car) | 0.722 (−0.008, n.s.) | **0.859 (+0.039, 95% CI +0.016 to +0.064)** |
| + all 5 spatial cues | 0.758 (+0.028, n.s.) | 0.840 (+0.020, p ≈ 0.06) |

![Results](docs/slide_results.png)

* **Once a pedestrian moves, box motion is enough.** With all frames, every model reaches a pedestrian-level AUC of about 0.93–0.95.
* **Early on, location helps a little.** On JAAD, road/curb position gives a borderline gain; on PIE, distance to the car gives the only clearly significant gain.
* **The gain is dataset dependent and modest**, in line with Dong (ACML 2024), who reports roughly +0.03 AUC on PIE from location and distance cues. JAAD has only 7–20 Stay pedestrians at the 1–3 s horizons, so those numbers are not conclusive.

Full tables: [`results/results_spatial.md`](results/results_spatial.md) (per run and pooled, all settings, 1/2/3 s horizons, cue knock-out) and [`results/robustness.csv`](results/robustness.csv) (bootstrap check under three score normalisations).

> **Note on pooling.** Our first pooled analysis centred each fold's scores on its own validation threshold, which made the JAAD gain look like +0.15. Calibration-free pooling (rank or z-score within each fold) gives about +0.05, and that is what is reported. `src/analysis.py` reproduces the comparison.

A 46-second walkthrough is in [`docs/spatial_context_demo.mp4`](docs/spatial_context_demo.mp4).

## Method

| Step | Details |
|---|---|
| Tracks | Ground-truth boxes. JAAD: pedestrians with `crossing` ∈ {0, 1} (586: 495 Cross / 91 Stay). PIE: 1,374 (519 Cross / 855 Stay). |
| Event frame | JAAD `decision_point` (227 crossers without one are excluded from the before-decision-point setting only); PIE `crossing_point` (PIE has no decision point). |
| Sampling | One sample every 5 frames; windows of 10 samples (46 frames ≈ 1.5 s); label = the pedestrian's `crossing`. |
| Box cues (6) | Centre x/W and y/H, velocity over 5 frames, area ratio vs. 5 frames ago, aspect ratio. |
| Spatial cues (5) | One-hot road / sidewalk, read from a thin strip just below the box (person pixels ignored); signed distance from the feet to the road edge ÷ box height (positive on the sidewalk, negative on the road, where it is minus the distance to the nearest sidewalk/terrain pixel); its change over 5 frames; log median metric depth inside the box. |
| Scene models | SegFormer-B2 Cityscapes (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`, 1280×720 input) and Depth Anything V2 Metric-Outdoor-Small (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`), fp16; geometry computed on a 640×360 map. |
| Model | Per-group 2-layer MLP → concatenated → projected 64-d token per sample → learned positional encoding → 2-layer Transformer encoder (4 heads) → mean pool → logit. Box-only = the same network with only the box group. Modality dropout p = 0.15 per group. |
| Training | Adam (lr 1e-3, weight decay 1e-4), batch 256, ≤ 40 epochs, early stopping on validation AUC (patience 10), class-balanced BCE, features standardised with training-split statistics only. |
| Protocol | JAAD: 5-fold GroupKFold by video, 20% of the training videos held out for validation, 3 seeds. PIE: official split (train set01/02/04, val set05/06, test set03), 3 seeds. |
| Settings | All frames; before the decision point; plus pedestrian-level evaluation 1, 2 and 3 s before the event. |
| Ablation | B (box), BS (box + all 5), BS_road (box + road label + distance), BS_depth (box + depth). |

## Repository layout

```
src/
  config.py          paths (PED_DATA) and protocol constants
  build_tracks.py    JAAD / PIE annotations -> per-frame ground-truth tracks
  verify_videos.py   checks every video opens and covers its annotations
  extract_scene.py   SegFormer + Depth Anything -> spatial cues per pedestrian per sampled frame
  features.py        box + spatial features, 10-sample windows
  model.py           fusion Transformer (box-only baseline = one group)
  train.py           training / evaluation for both protocols and settings
  report.py          tables -> results/results_spatial.md
  analysis.py        bootstrap robustness check -> results/robustness.csv
scripts/             Windows .bat wrappers, run in order 00 -> 08 (each logs to PED_DATA/logs)
results/             metrics per run, pooled metrics, robustness check, per-window test predictions (preds/)
docs/                slides, example overlays, demo video
```

## Data

The datasets are **not** included. Download them from their official sources and accept their terms:

* **JAAD**: annotations from [github.com/ykotseruba/JAAD](https://github.com/ykotseruba/JAAD) (branch `JAAD_2.0`), clips from the York University server linked there (`JAAD_clips.zip`, ~3 GB).
* **PIE**: annotations from [github.com/aras62/PIE](https://github.com/aras62/PIE) (unzip the three annotation archives), videos from the York University server linked there (53 clips, ~69 GB).

Expected layout under `PED_DATA` (default `~/ped_data`, override with the `PED_DATA` environment variable):

```
ped_data/
  ann/JAAD-JAAD_2.0/            JAAD repo (annotations + jaad_data.py)
  ann/PIE-master/               PIE repo (annotations/ unzipped, utilities/pie_data.py)
  videos/JAAD_clips/video_XXXX.mp4
  videos/PIE_clips/setXX/video_XXXX.mp4
  models/                       optional local copies of the two scene models (scripts/00_get_models.bat)
```

## Reproducing

Windows: double-click the scripts in `scripts/` in order (`00_get_models` … `08_train_pie`). They activate Anaconda from `%LOCALAPPDATA%\anaconda3`; edit `scripts/_env.bat` if yours is elsewhere.

Any OS:

```bash
pip install -r requirements.txt
export PED_DATA=~/ped_data
cd src
python build_tracks.py --ds both
python verify_videos.py --ds jaad && python verify_videos.py --ds pie
python extract_scene.py --ds jaad --max_videos 2 --max_frames 600 --vis 12 --tag smoke   # smoke test
python extract_scene.py --ds jaad --vis 30
python extract_scene.py --ds pie --vis 30
python train.py --ds jaad --protocol cv
python train.py --ds pie --protocol official
python report.py && python analysis.py
```

Extraction and training are resumable: re-running skips finished videos and runs.

**Compute (as run):** RTX 5070 (12 GB). Spatial extraction took 19 min (JAAD, 12,410 frames) and 42 min (PIE, 44,393 frames, 833k decoded) at about 145 W GPU; training took 17 min (JAAD, 120 runs) and 5 min (PIE, 24 runs). Peak GPU memory for extraction was 6.2 GB.

**Known quirk:** `scripts/_gpu_log_stop.bat` stops *every* `nvidia-smi` logger, so if two steps run at once, the first to finish ends the other's power log early.

## References

* Achaji et al., *Is attention to bounding boxes all you need for pedestrian action prediction?*, IEEE IV 2022 (box-only Transformer baseline).
* Dong, *Pedestrian Cross Forecasting with Hybrid Feature Fusion*, ACML 2024 (location and distance cues).
* Rasouli et al., JAAD (ICCVW 2017) and PIE (ICCV 2019) datasets; Kotseruba et al., benchmark (WACV 2021).
* Xie et al., SegFormer (NeurIPS 2021); Yang et al., Depth Anything V2 (NeurIPS 2024).
#   p e d e s t r i a n - d e t e c t i o n - u s i n g - s p a t i a l - c o n t e x t  
 