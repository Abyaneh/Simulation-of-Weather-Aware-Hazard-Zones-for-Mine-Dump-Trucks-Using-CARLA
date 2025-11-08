# Real-time Collision Avoidance Smart System (Open-Pit Mining)

<p align="center">
  <img src="Images/Good%20frame/frame_1757527038_000595.png" width="820" alt="System preview frame"/>
</p>

<p align="center">
  <b>Safety-zone detection • TTC/THW • Weather-aware braking • CARLA 0.10.0 (UE5.5)</b>
</p>

---

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-optional-EE4C2C.svg)](#)
[![CARLA](https://img.shields.io/badge/CARLA-0.10.0-2CA05A.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Table of Contents

* [Overview](#overview)
* [Key Features](#key-features)
* [Architecture](#architecture)
* [Repository Structure](#repository-structure)
* [Quick Start](#quick-start)
* [Notebooks](#notebooks)
* [Controls & Shortcuts](#controls--shortcuts)
* [Configuration](#configuration)
* [Results & Media](#results--media)
* [Data & Logging](#data--logging)
* [Road Weather Classifier](#road-weather-classifier)
* [Dataset & Splits](#dataset--splits)
* [FAQ](#faq)
* [Citations & References](#citations--references)
* [Contributing](#contributing)
* [License](#license)
* [Acknowledgements](#acknowledgements)

- [Citations & References](#citations--references)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

This repository contains my B.Sc. capstone project **“Real-time Collision Avoidance Smart System for Dump Trucks in Open-Pit Mines.”** It runs in **CARLA 0.10.0 (UE5.5)** on the **Mine_01** map and renders **dynamic yellow/red safety zones** over the road, estimates **distance, relative speed, TTC, THW**, and adjusts the split between zones using a **weather-aware braking model**. The pipeline logs rich CSV data, records annotated videos and charts, and supports both **online** and **offline** IPM-based distance estimation.

> **Why it matters:** mining trucks are heavy and blind-spotted. This system gives an on-screen “air-bag early warning” by fusing multiple distance sources, smoothing with a Kalman filter, and scaling hazard zones by friction (dry / wet / snowy-icy / dusty-dry).

---

## Key Features

* **Two-band Safety Zones (Yellow/Red)**

  * Horizontal split automatically adapts with speed & road friction.
  * Road-aware polygon hugs lane edges using the semantic mask.
* **Multi-source Distance Fusion (robust & range-aware)**

  * Depth (raw & segmented band median), **Ground-Plane** (from camera pose), **Calibration-corrected depth**, **IPM-y / IPM-h**, **2D IPM (online + offline)**, and **CurveFit(height)**.
  * Confidence-weighted blending + outlier trimming; **KF(d, v, a)** with RTS smoothing.
* **Ego & Target Velocity**

  * Ego from Δloc/Δt fused with **optical-flow speed**; bias-corrected.
  * Relative speed from **Savitzky–Golay derivative** of fused distance.
* **Weather-Aware Braking Model**

  * Friction μ per class: SunnyDry, RainyWet, SnowyIcy, DustyDry.
  * Class from a lightweight CNN (PyTorch) via `WeatherRuntime` (auto + manual lock).
* **Production-style Telemetry**

  * **CSV logs** for every frame, **per-second summaries**, **Excel exports**.
  * **Chart recorder** (distance/velocity/yaw multi-panes) + saved collages.
* **Usability**

  * Live HUD with sparkline tiles, **video recording** of the annotated preview, 4-click **ROI calibration** persisted to JSON/TXT.

---

## Architecture

```mermaid
flowchart LR
  A[CARLA 0.10.0<br/>Mine_01] --> S1[RGB cam]
  A --> S2[Semantic seg]
  A --> S3[Depth]
  S1 --> P1[WeatherRuntime (CNN class probs)]
  S2 --> P2[Road mask & vehicles]
  S3 --> P3[Depth band stats]
  S1 --> P4[Optical flow speed]
  P2 --> P5[Vehicle boxes + splitting + smoothing]
  P3 --> F1[Distance sources: depth_raw/cal, GP, IPM_y/h, IPM2D, poly_h]
  P5 --> F1
  P4 --> F2[Ego speed fusion]
  P1 --> Z1[Stop scale & zone split]
  F1 --> KF[Kalman Filter (d,v,a) + RTS]
  KF --> M1[Hazard metrics TTC/THW]
  Z1 --> O1[Overlay yellow/red zones]
  M1 --> O1
  O1 --> V1[HUD / Video]
  KF --> L[CSV logs / Charts]
```

---

## Repository Structure

```
.
├── src/
│   ├── safety_ttc_eval.py
│   ├── weather_runtime.py
│   ├── data_collector.py
│   └── ipm_offline_coeffs.json
├── Images/
│   ├── Good frame/
│   │   └── frame_1757527038_000595.png
│   ├── Different_Weather/
│   │   ├── SunnyDryMine_011755998776_000144_pred.jpg
│   │   ├── RainyWetMine_011756115839_000042_pred.jpg
│   │   ├── SnowyIcyMine_011756115539_000236_pred.jpg
│   │   └── DustyDryMine_011756004580_000399_pred.jpg
│   ├── Charts/
│   │   └── charts_all_long.png
│   └── Classifier/
│       ├── Train.Valid_Loss.png
│       └── Confusion Matrix.png
├── out_speed/
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1) Prerequisites

* **CARLA 0.10.0 (UE5.5)** with the **Mine_01** map
* Python **3.9+**
* Windows/Linux (tested on Windows)

### 2) Install

```bash
git clone https://github.com/Abyaneh/Simulation-of-Weather-Aware-Hazard-Zones-for-Mine-Dump-Trucks-Using-CARLA.git
cd Simulation-of-Weather-Aware-Hazard-Zones-for-Mine-Dump-Trucks-Using-CARLA
pip install -r requirements.txt
```

**Minimal requirements.txt**

```text
carla~=0.10
numpy>=1.26
opencv-python>=4.8
pandas>=2.0
torch>=2.1; platform_system!="Darwin"
```

### 3) Run CARLA & the system

```bash
# Start CARLA server (localhost:2000), then:
python src/safety_ttc_eval.py
```

---

## Notebooks

**Training (Weather Classifier) — Open in Colab**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](COLAB_TRAIN_URL)
→ A notebook to train the ResNet‑18 weather classifier on four classes (SunnyDry, RainyWet, SnowyIcy, DustyDry). Exports `best.pt` for `weather_runtime.py`.

**Runtime Demo (Optional) — Open in Colab**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](COLAB_RUNTIME_URL)
→ Lightweight demo: visualize hazard‑zone logic on sample frames and parse `risk_log.csv` (no CARLA server in Colab).

> Replace `<COLAB_TRAIN_URL>` and `<COLAB_RUNTIME_URL>` with your notebook links. If your .ipynb files live in the repo, the Colab URL format is:
> `https://colab.research.google.com/github/<USER>/<REPO>/blob/main/path/to/notebook.ipynb`

## Controls & Shortcuts

* `q` – quit
* `v` – toggle annotated video recording (`out_speed/<run_tag>/out_annotated.mp4`)
* `z` – record per-chart videos in `charts/`
* `g` – show/hide charts window
* `t` – box label mode: Best / Compact / Full
* `1..4` – manual weather lock
* **4-click** in **CAL mode** – save road ROI (JSON/TXT)

> Yellow/Red split from `stopping_scale(v, weather)`; μ from the predicted class.

---

## Configuration

Key params in `src/safety_ttc_eval.py`:

* `MAP_NAME = "Mine_01"`
* `CLASS_NAME = "DustyDry"` (initial; auto-overridden)
* `CAPTURE_FPS, W, H, FOV, DEPTH_FAR_M`
* Fusion toggles: `USE_IPM_Y`, `USE_IPM_H`, `USE_CURVEFIT_H`, `OFFLINE_IPM`
* KF: adaptive `Q`, `CLAMP_TTC_MAX`, `VREL_EPS`

```python
weather = WeatherRuntime(
    class_order=("SunnyDry","DustyDry","SnowyIcy","RainyWet"),
    weights_path=r".../best.pt",
    device="cuda" or "cpu",
)
```

Optional offline 2D-IPM: place `ipm_offline_coeffs.json` beside the scripts.

---

## Results & Media

### Demo Video

* ▶️ **Full presentation**: [Watch on YouTube](YOUTUBE_URL)
  or [Google Drive](DRIVE_URL)
  or direct MP4 in repo (use Git LFS): [`Images/Videos/demo_full_run.mp4`](Images/Videos/demo_full_run.mp4)

> **Tip:** For large videos, enable Git LFS:
>
> ```bash
> git lfs install
> git lfs track "*.mp4"
> git add .gitattributes
> ```

### Overlays by Weather

<p align="center">
  <img src="Images/Different_Weather/SunnyDryMine_011755998776_000144_pred.jpg" alt="SunnyDry overlay" width="45%"/>
  <img src="Images/Different_Weather/RainyWetMine_011756115839_000042_pred.jpg" alt="RainyWet overlay" width="45%"/>
</p>
<p align="center">
  <img src="Images/Different_Weather/SnowyIcyMine_011756115539_000236_pred.jpg" alt="SnowyIcy overlay" width="45%"/>
  <img src="Images/Different_Weather/DustyDryMine_011756004580_000399_pred.jpg" alt="DustyDry overlay" width="45%"/>
</p>

### Charts collage

<p align="center">
  <img src="Images/Charts/charts_all_long.png" alt="Charts long panel" width="600"/>
</p>

---

## Data & Logging

Each run creates `out_speed/<timestamp>/`:

* `risk_log.csv` — per-frame telemetry (time, weather, split ratio, box geometry, fused distances, KF states, TTC/THW, yaw, …)
* `weather_per_frame.csv`, `weather_per_second.csv`, `weather_summary.csv`
* `charts/*.mp4`, `*_final.png`
* `out_annotated.mp4`
* `riskzone4_clicks.json|.txt` — saved 4-point ROI

---

## Road Weather Classifier

`src/weather_runtime.py` wraps a small CNN (PyTorch) predicting one of: **SunnyDry / RainyWet / SnowyIcy / DustyDry**.

**Performance**

* **Best Val Acc = 98.69% (epoch 30)**
* **Test Acc = 98.31%** with per-class accuracies ≈98.2–98.4%.

**Open in Colab**
[![Train Classifier in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_trueFPi26dT0AfolbYrgGdKtMiifyn4?authuser=3#scrollTo=T144LvrauEyK)

**Model architecture & training (Colab)**

* **Backbone:** `torchvision.models.resnet18`
* **Head:** `nn.Linear(512, 4)` (4 classes)
* **Input:** 224×224 RGB, ImageNet normalization
* **Loss/Opt:** Cross-Entropy, AdamW/SGD + cosine/step LR, early stopping on val acc
* **Env:** Google Colab GPU; mixed precision (optional)
* **Splits:** class-balanced train/valid/test

**Plots**

<p align="center">
  <img src="Images/Plot%20and%20confusion%20matrix/Train.Valid_Loss.png" alt="Train vs Valid Loss & Validation Acc" width="49%"/>
  <img src="Images/Plot%20and%20confusion%20matrix/Confusion%20Matrix.png" alt="Confusion Matrix & Per-class Acc (TEST)" width="49%"/>
</p>

**Reproduce (outline)**

```bash
# dataset/{SunnyDry,RainyWet,SnowyIcy,DustyDry}/
# train in Colab / local, export best.pt, set path in weather_runtime.py
```

## Dataset & Splits

Four-class road-weather dataset collected from **CARLA Mine_01**; class-balanced and split with **≈70/15/15** stratification.

**Folder layout**

```text
dataset/
  SunnyDry/
  RainyWet/
  SnowyIcy/
  DustyDry/
```

**Counts**

| Split       |  SunnyDry |  RainyWet |  SnowyIcy |  DustyDry |     Total |
| ----------- | --------: | --------: | --------: | --------: | --------: |
| Train       |     1,465 |     1,591 |     1,622 |     1,652 |     6,330 |
| Valid       |       314 |       340 |       347 |       354 |     1,355 |
| Test        |       315 |       342 |       349 |       354 |     1,360 |
| **Overall** | **2,094** | **2,273** | **2,318** | **2,360** | **9,045** |

> (2‑3) Four-class dataset statistics after 70/15/15 split.

**Access the dataset**

* 🔗 **Dataset ZIP**: [Download](DATASET_URL)
* 🔗 **Mirror** (Kaggle/Drive): [Open](DATASET_MIRROR_URL)

**Notes**

* Prefer **external hosting** or **Git LFS** (avoid pushing raw images directly).
* If your dataset root differs, update paths in the Colab notebook / local `train.py` accordingly.

## FAQ

**Q:** Does the system require YOLO?
**A:** Not for CARLA. Vehicle boxes come from the semantic stream. (YOLO was used in earlier real-footage tests.)

**Q:** How is TTC computed?
**A:** From KF-smoothed distance + robust derivative (Savitzky–Golay), with guards on small |v_rel| and display clamp.

**Q:** Why multiple distance sources?
**A:** Each fails somewhere; fusion + trimming + confidences gives stability.

**Q:** Offline IPM JSON required?
**A:** Optional; the script falls back to other sources.

---

## Citations & References

* Dosovitskiy et al., **CARLA**, CoRL 2017
* Paszke et al., **PyTorch**, NeurIPS 2019
* OpenCV Documentation
* TorchVision (ResNet-18)

```bibtex
@misc{MalekiAbyaneh2025RCASS,
  title  = {Real-time Collision Avoidance Smart System for Dump Trucks in Open-Pit Mines},
  author = {Mohammad Maleki Abyaneh},
  year   = {2025},
  note   = {GitHub repository}
}
```

---

## Contributing

1. Fork
2. `git checkout -b feature/your-idea`
3. `git commit -m "Add your idea"`
4. `git push origin feature/your-idea`
5. Open a PR

---

## License

MIT — see [LICENSE](LICENSE)

---

## Acknowledgements

* K. N. Toosi University of Technology (B.Sc. Project)
* CARLA team & community
* Friends who tested Mine_01 scenarios

<details>
<summary><b>خلاصه فارسی پروژه</b></summary>
این پروژه یک سیستم «هوشمند جلوگیری از برخورد» برای دامپ‌تراک‌ها در معادن روباز است که در CARLA اجرا می‌شود. سیستم، ناحیه‌های خطر (زرد/قرمز) را به‌صورت پویا رسم می‌کند، فاصله و سرعت نسبی را با ادغام چند منبع برآورد و با فیلتر کالمن نرم می‌کند، و اندازه ناحیه‌ها را بر اساس شرایط آب‌وهوا تنظیم می‌کند. لاگ CSV، نمودار و ویدئوی دارای حاشیه‌نویسی ذخیره می‌شود.
</details>


<details>
<summary><b>خلاصه فارسی پروژه</b></summary>
این پروژه یک سیستم «هوشمند جلوگیری از برخورد» برای دامپ‌تراک‌ها در معادن روباز است که در CARLA اجرا می‌شود. سیستم، ناحیه‌های خطر (زرد/قرمز) را به‌صورت پویا رسم می‌کند، فاصله و سرعت نسبی را با ادغام چند منبع برآورد و با فیلتر کالمن نرم می‌کند، و اندازه ناحیه‌ها را بر اساس شرایط آب‌وهوا تنظیم می‌کند. لاگ CSV، نمودار و ویدئوی دارای حاشیه‌نویسی ذخیره می‌شود.
</details>

> *Back to Top*: [▲](#Real-time-Collision-Avoidance-Smart-System-Open-Pit-Mining)
