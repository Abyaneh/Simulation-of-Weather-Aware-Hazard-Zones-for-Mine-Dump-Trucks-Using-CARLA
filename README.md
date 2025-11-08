# Real‑time Collision Avoidance Smart System (Open‑Pit Mining)

<p align="center">
  <img src="docs/media/hero_truck_banner.png" alt="Dump truck hazard zone" width="820"/>
</p>

<p align="center">
  <b>Safety‑zone detection • TTC/THW • Weather‑aware braking • CARLA 0.10.0 (UE5.5)</b>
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
* [Controls & Shortcuts](#controls--shortcuts)
* [Configuration](#configuration)
* [Results & Media](#results--media)
* [Data & Logging](#data--logging)
* [Road Weather Classifier](#road-weather-classifier)
* [FAQ](#faq)
* [Citations & References](#citations--references)
* [Contributing](#contributing)
* [License](#license)
* [Acknowledgements](#acknowledgements)

---

## Overview

This repository contains my B.Sc. capstone project **“Real‑time Collision Avoidance Smart System for Dump Trucks in Open‑Pit Mines.”** It runs in **CARLA 0.10.0 (UE5.5)** on the **Mine_01** map and renders **dynamic yellow/red safety zones** over the road, estimates **distance, relative speed, TTC, THW**, and adjusts the split between zones using a **weather‑aware braking model**. The pipeline logs rich CSV data, records annotated videos and charts, and supports both **online** and **offline** IPM‑based distance estimation.

> **Why it matters:** mining trucks are heavy and blind‑spotted. This system gives an on‑screen “air‑bag early warning” by fusing multiple distance sources, smoothing with a Kalman filter, and scaling hazard zones by friction (dry / wet / snowy‑icy / dusty‑dry).

---

## Key Features

* **Two‑band Safety Zones (Yellow/Red)**

  * Horizontal split automatically adapts with speed & road friction.
  * Road‑aware polygon hugs lane edges using the semantic mask.
* **Multi‑source Distance Fusion (robust & range‑aware)**

  * Depth (raw & segmented band median), **Ground‑Plane** (from camera pose), **Calibration‑corrected depth**, **IPM‑y / IPM‑h**, **2D IPM (online + offline)**, and **CurveFit(height)**.
  * Confidence‑weighted blending + outlier trimming; **KF(d, v, a)** with RTS smoothing.
* **Ego & Target Velocity**

  * Ego from Δloc/Δt fused with **optical‑flow speed**; bias‑corrected.
  * Relative speed from **Savitzky–Golay derivative** of fused distance.
* **Weather‑Aware Braking Model**

  * Friction μ per class: SunnyDry, RainyWet, SnowyIcy, DustyDry.
  * Class from a lightweight CNN (PyTorch) via `WeatherRuntime` (auto + manual lock).
* **Production‑style Telemetry**

  * **CSV logs** for every frame, **per‑second summaries**, **Excel exports**.
  * **Chart recorder** (distance/velocity/yaw multi‑panes) + saved collages.
* **Usability**

  * Live HUD with sparkline tiles, **video recording** of the annotated preview, 4‑click **ROI calibration** persisted to JSON/TXT.

---

## Architecture

```mermaid
flowchart LR
  A[CARLA 0.10.0 \n Mine_01] --> S1[RGB cam]
  A --> S2[Semantic seg]
  A --> S3[Depth]
  S1 --> P1[WeatherRuntime \n (CNN class probs)]
  S2 --> P2[Road mask & vehicles]
  S3 --> P3[Depth band stats]
  S1 --> P4[Optical flow speed]
  P2 --> P5[Vehicle boxes \n + splitting + smoothing]
  P3 --> F1[Distance sources: \n depth_raw/cal, GP, IPM_y/h, IPM2D, poly_h]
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
│   ├── safety_ttc_eval.py         # Main end‑to‑end script (graphs, video, CSV)
│   ├── weather_runtime.py         # CNN weather classifier (auto + manual)
│   ├── data_collector.py          # Dataset utilities (optional)
│   └── ipm_offline_coeffs.json    # (optional) offline IPM2D model
├── Images/
│   ├── Good frame/
│   │   └── frame_*.png
│   ├── Different_Weather/
│   │   ├── SunnyDryMine_*.jpg
│   │   ├── RainyWetMine_*.jpg
│   │   ├── SnowyIcyMine_*.jpg
│   │   └── DustyDryMine_*.jpg
│   ├── Charts/
│   │   └── charts_all_long.png
│   └── Classifier/
│       ├── train_valid_loss.png         # (rename from Train.Valid_Loss.png)
│       └── confusion_matrix.png         # (rename from Confusion Matrix.png)
├── out_speed/                     # Auto‑created runs (CSV/MP4/charts)
├── requirements.txt
├── LICENSE
└── README.md
```

> **Tip:** keep image paths relative (e.g., `Images/…`) so forks render correctly. If your files currently have spaces in their names (e.g., `Confusion Matrix.png`), prefer renaming to snake_case (`confusion_matrix.png`).

> **Tip:** copy your provided images/videos into `docs/media/` and update the links below. Suggested mappings:
>
> * `SunnyDry_example.jpg` ← `SunnyDryMine_011755998776_000144_pred.jpg`
> * `RainyWet_example.jpg` ← `RainyWetMine_011756115839_000042_pred.jpg`
> * `SnowyIcy_example.jpg` ← `SnowyIcyMine_011756115539_000236_pred.jpg`
> * `DustyDry_example.jpg` ← `DustyDryMine_011756004580_000399_pred.jpg`
> * `charts_all_long.png`  ← exported long panel from a run
> * `demo_full_run.mp4`    ← your presentation video

---

## Quick Start

### 1) Prerequisites

* **CARLA 0.10.0 (UE5.5)** with the **Mine_01** map
* Python **3.9+**
* Windows/Linux (tested on Windows)

### 2) Install

```bash
# clone your repo
git clone https://github.com/<USER>/<REPO>.git
cd <REPO>

# (recommended) create a venv, then
pip install -r requirements.txt
```

**Minimal requirements.txt** (you can adjust versions to your environment):

```text
carla~=0.10
numpy>=1.26
opencv-python>=4.8
pandas>=2.0
torch>=2.1; platform_system!="Darwin"  # optional but needed for WeatherRuntime
```

### 3) Run CARLA & the system

```bash
# 1) Start CARLA 0.10.0 server (default localhost:2000)
# 2) Launch the main script
python src/safety_ttc_eval.py
```

The script loads **Mine_01**, spawns an ego dump truck and NPC trucks, attaches **RGB / Semantic / Depth** sensors, and opens a live preview with overlays, logs, and (optionally) chart recording.

---

## Controls & Shortcuts

Inside the preview window:

* `q` – quit
* `v` – toggle video recording of the annotated preview (`out_speed/<run_tag>/out_annotated.mp4`)
* `z` – record per‑chart videos (distance, speeds, yaw) in `charts/`
* `g` – show/hide the live charts window
* `t` – **box label mode**: Best / Compact / Full
* `1..4` – **manual weather lock** (also enables/refreshes the auto‑weather; class mapping shown in HUD)
* **4‑click** in **CAL mode** – save the road ROI (JSON/TXT). (Enable CAL via on‑screen toggle / small code flag.)

> The **yellow/red** split is driven by `stopping_scale(v, weather)`; μ comes from the predicted weather class.

---

## Configuration

Most runtime knobs live at the top of `src/safety_ttc_eval.py`. Important ones:

* `MAP_NAME = "Mine_01"`
* `CLASS_NAME = "DustyDry"` (initial; later auto‑overridden by `WeatherRuntime`)
* `CAPTURE_FPS, W, H, FOV, DEPTH_FAR_M`
* **Distance Fusion:** `USE_IPM_Y`, `USE_IPM_H`, `USE_CURVEFIT_H`, `OFFLINE_IPM`
* **KF:** adaptive `Q` (via innovation EMA), `CLAMP_TTC_MAX`, `VREL_EPS`
* **WeatherRuntime:** update the `weights_path` to your `best.pt`

```python
# WeatherRuntime weights path (update to your local path)
weather = WeatherRuntime(
    class_order=("SunnyDry","DustyDry","SnowyIcy","RainyWet"),
    weights_path=r".../best.pt",
    device="cuda" or "cpu",
    ...
)
```

Optional offline 2D‑IPM (for distance from y_bottom & box height): put `ipm_offline_coeffs.json` beside the scripts.

---

## Results & Media

<p align="center">
  <img src="docs/media/SunnyDry_example.jpg" alt="SunnyDry overlay" width="45%"/>
  <img src="docs/media/RainyWet_example.jpg" alt="RainyWet overlay" width="45%"/>
</p>
<p align="center">
  <img src="docs/media/SnowyIcy_example.jpg" alt="SnowyIcy overlay" width="45%"/>
  <img src="docs/media/DustyDry_example.jpg" alt="DustyDry overlay" width="45%"/>
</p>

**Charts collage** (auto‑saved at end of a run):

<p align="center">
  <img src="docs/media/charts_all_long.png" alt="Charts long" width="900"/>
</p>

**Full‑run demo** (presentation video):

> ▶️ `docs/media/demo_full_run.mp4`
> *(replace this with a public link if you prefer)*

---

## Data & Logging

Each run creates `out_speed/<timestamp>/` with:

* `risk_log.csv` — per‑frame telemetry (time, weather, split ratio, box geometry, distances, ipm2d/conf, KF states, TTC/THW, yaw, …)
* `weather_per_frame.csv`, `weather_per_second.csv`, `weather_summary.csv` — classifier logs
* `charts/*.mp4` — distance/speed/yaw panel recordings (+ `*_final.png`, long panels)
* `out_annotated.mp4` — video with overlays
* `riskzone4_clicks.json|.txt` — saved 4‑point ROI for the road polygon

> Use `pandas`/Excel to filter frames where `level == red` or `ttc_true_lt3s == 1` for incident mining.

---

## Road Weather Classifier

`src/weather_runtime.py` wraps a small CNN (PyTorch) that predicts one of four classes:

* **SunnyDry**, **RainyWet**, **SnowyIcy**, **DustyDry**

In our internal tests on Mine_01 frames, the model achieved **98.69%** best **validation accuracy** (epoch 30) and **98.31%** **test accuracy** with near‑uniform per‑class results (~98.2–98.4%). The classifier is optional; you can also lock the class manually with keys `1..4`.

> Replace `weights_path` with your `best.pt`. When available, TTA and EMA smoothing are enabled for stability.

### Model architecture & training (Colab)

* **Backbone:** `torchvision.models.resnet18(weights=None or ImageNet)`
* **Head:** replace final FC with `nn.Linear(512, 4)` for 4 weather classes
* **Input:** 224×224 RGB, **normalize** with ImageNet stats
* **Loss/Opt:** Cross‑Entropy, typical optimizer (e.g., AdamW/SGD), cosine or step LR; early stopping by valid acc
* **Environment:** Google Colab GPU; PyTorch + Torchvision; mixed precision (optional)
* **Splits:** train/valid/test (class‑balanced)

### Plots (training & evaluation)

<p align="center">
  <img src="Images/Classifier/train_valid_loss.png" alt="Train vs Valid Loss & Validation Accuracy" width="49%"/>
  <img src="Images/Classifier/confusion_matrix.png" alt="Confusion Matrix & Per‑class Accuracy (TEST)" width="49%"/>
</p>

### Quick reproduce (outline)

```bash
# 1) Put images under dataset/{SunnyDry,RainyWet,SnowyIcy,DustyDry}/
# 2) Run the Colab notebook or a local train.py (not included here by default)
# 3) Export weights as best.pt and set the path in weather_runtime.py
```

---

## FAQ

**Q: Does the system require YOLO?**
*A:* No. Vehicle boxes come from the **semantic segmentation** stream in CARLA. (YOLO was used in earlier experiments for real footage.)

**Q: How is TTC computed?**
*A:* From the **KF‑smoothed distance** and a **robust derivative** (Savitzky–Golay). We also guard low closing speeds with `VREL_EPS` and clamp large TTCs for display.

**Q: Why multiple distance sources?**
*A:* Each has a failure mode (e.g., depth noise near edges, GP invalid at shallow rays). Fusion + trimming + confidence weighting gives stable estimates across ranges.

**Q: Can I run without the offline IPM JSON?**
*A:* Yes. The script falls back to online IPM or the other sources.

**Q: Where is the danger split coming from?**
*A:* `stopping_scale(v, weather)` outputs a 0–1 factor using μ per weather; that fraction maps to a scanline `y_split` inside the road polygon (yellow above, red below).

---

## Citations & References

* Dosovitskiy, A., et al. “**CARLA: An Open Urban Driving Simulator**,” CoRL, 2017.
* Paszke, A., et al. “**PyTorch: An Imperative Style, High‑Performance Deep Learning Library**,” NeurIPS, 2019.
* OpenCV Documentation.
* TorchVision (ResNet‑18) — used in earlier classifier baselines.

If you use this repo, please cite it as:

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

Pull requests are welcome! For major changes, please open an issue to discuss what you’d like to change.

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-idea`
3. Commit: `git commit -m "Add your idea"`
4. Push: `git push origin feature/your-idea`
5. Open a PR

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

---

## Acknowledgements

* K. N. Toosi University of Technology (B.Sc. Project)
* CARLA team & community
* Everyone who helped test the Mine_01 scenarios

---

<details>
<summary><b>خلاصه فارسی پروژه</b></summary>

این پروژه یک سیستم «هوشمند جلوگیری از برخورد» برای دامپ‌تراک‌ها در معادن روباز است که در شبیه‌ساز CARLA اجرا می‌شود. سیستم، ناحیه‌های خطر (زرد/قرمز) را به‌صورت پویا رسم می‌کند، فاصله و سرعت نسبی را با ادغام چند منبع (Depth، IPM، Ground‑Plane و …) برآورد می‌کند، با فیلتر کالمن نرم می‌کند و با توجه به شرایط آب‌وهوا (خشک/خیس/برفی/گردوغبار) اندازه ناحیه‌ها را تنظیم می‌کند. لاگ‌های کامل CSV، نمودارها و ویدیوهای دارای حاشیه‌نویسی نیز ذخیره می‌شوند.

</details>

---

### TODO (nice‑to‑have)

* [ ] Replace `docs/media/demo_full_run.mp4` with a public link (or a smaller GIF)
* [ ] Add sample `ipm_offline_coeffs.json` (trim private data)
* [ ] Provide a tiny test run (5–10 s) in `docs/media/`
* [ ] Upload `requirements.txt` with pinned versions used for the defense
* [ ] Add a minimal Jupyter notebook to visualize `risk_log.csv`

---

> *Back to Top*: [▲](#realtime-collision-avoidance-smart-system-openpit-mining)
