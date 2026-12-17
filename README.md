# YOHO — You Only Hold Once

**Lightweight Single & Dual-Hand Grasp Ergonomics Evaluator (0–10 Scale · 9.12M Params · ~10.8 ms CPU ONNX · Runs in Browser)**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Browser%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Model Size](https://img.shields.io/badge/ONNX%20FP32-35.4%20MB%20(9.12M)-brightgreen.svg)](https://github.com/feedseawave/YOHO/releases/tag/v0.4.0)
[![CPU Latency](https://img.shields.io/badge/CPU%20Inference-~10.8%20ms%20(No%20PyTorch)-success.svg)](#quick-start-pure-cpu--zero-pytorch-required)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

**English** | [简体中文](README_ZH.md)

![YOHO v0.4 Hero Showcase](assets/yoho_hero_showcase.jpg)

---

## Overview

**YOHO (You Only Hold Once)** is a pure-vision (non-LLM), CPU-friendly multi-task neural network built for **Human Factors & Ergonomics** research and industrial design teams to evaluate handheld device grip comfort (smartphones, controllers, mice, handheld tools) from a **single RGB photo** — supporting both **single-hand (21 joints)** and **dual-hand (42 joints)** grasps with **native non-hand refusal**.

> **Try it instantly with zero installation:** Open the [YOHO Live Browser Demo](https://huggingface.co/spaces/feedseawave/YOHO) — powered by `onnxruntime-web` (WebAssembly). Every photo stays **100% locally in your browser** (zero server upload).

### What's New in YOHO v0.4? (Honest 3-Stage Hybrid Pipeline)
Rather than forcing a single 9M model trained on 32k bare-hand FreiHAND poses to simultaneously solve open-world object rejection, pixel-accurate finger tracking, and biomechanical torque scoring, YOHO v0.4 pairs **two lightweight pretrained Google MediaPipe models (Apache 2.0)** with **our trained 9.12M YOHO ergonomics network** — all mirrored on Hugging Face and cached automatically for zero-config, out-of-the-box use:

- **Stage 1 — Hand Localization (`MediaPipe HandLandmarker`, 7.5 MB, Apache 2.0)**: Automatic `original → 30% BORDER_REPLICATE padded` pass rescues tight close-ups and renders accurate **21- or 42-joint 2D skeletons** (plus sanity-gated 3D joint angles in Python ensemble mode).
- **Stage 2 — Device Detection & CoM Approximation (`EfficientDet-Lite0`, 4.6 MB, Apache 2.0)**: Detects `cell phone` / `remote` bounding boxes to approximate the device **Center-of-Mass (CoM)** from its 2D box center (assuming uniform mass distribution, shown as a cyan `CoM` crosshair & lever-arm line) and provide **dual-stage non-hand filtering** (when neither a hand nor a device is detected, the image is rejected without drawing a skeleton; 10/10 non-hand crops plus 1 standalone phone were rejected in our small local check, though pretrained detectors can still misfire on unusual edge cases).
- **Stage 3 — YOHO v0.4 Neural Ergonomics Scorer (`yoho_v0_4.onnx`, 9.12M, 35.37 MB, ~10.8 ms/hand CPU)**: Upgraded from v0.3 with **Spatial FPN (`14×14` + `7×7`) + DSNT + joint-attention pooling**, **3D-perspective bright/dark-UI phone synthesis**, **side-bezel thumb stretch gating**, **mask-extracted real-photo hard negatives**, and **dual-hand bilateral CoM counterbalance**. When a phone is detected without visible hand landmarks (e.g., gloves or heavy occlusion), YOHO's `hand_presence` head (`>= 0.78`) separates occluded grasps (score-only visual estimate, skeleton intentionally hidden) from standalone phones on a desk (rejected).
- **100% Client-Side Browser Demo (`web_demo/`)**: Zero-backend static HTML/JS app using `onnxruntime-web` + MediaPipe WASM + browser Cache API — open one link, drop any photo, zero toggles or installs.

### 0–10 Biomechanical Dimensions
> **Label provenance:** FreiHAND contains 3D hand coordinates only (no comfort ratings). All 0–10 training targets and 21-joint strain maps are **deterministic, rule-based heuristic biomechanical proxy scores** computed from FreiHAND 3D joint angles and synthetic phone geometry (`src/ergonomics.py`) — **not human subjective ratings**. To align scores to real user perception, calibrate with 30–100 lab ratings via `src/calibrate.py`.
1. **Thumb Comfort (`thumb`)** — TMC/MCP abduction, flexion, hyper-extension, and gated cross-palm over-reach;
2. **Four-Finger Posture (`finger_posture`)** — deviation from neutral functional resting ROM & dorsal hyper-extension;
3. **Splay & Tendon Synergy (`splay_synergy`)** — inter-finger splay and ring/pinky divergence (*pinky-shelf* compensation);
4. **Grip Arch (`grip_arch`)** — functional palm-closure and thumb-opposition envelope;
5. **CoM Torque Balance (`com_balance`)** — portrait top-heavy overhang, landscape lateral-cantilever tipping torque, and bilateral dual-hand counterbalance.

---

## Architecture

```mermaid
flowchart LR
    A["Single RGB Photo"] --> B["Stage 1: MediaPipe HandLandmarker (orig -> 30% pad)"]
    A --> C["Stage 2: EfficientDet-Lite0 (cell phone / remote)"]
    B --> D{"0 / 1 / 2 Hands?"}
    C --> D
    D -->|"0 Hands, 0 Device"| R["Hard Refusal (0 Skeletons)"]
    D -->|"0 Hands, 1+ Device"| O["Stage 3: YOHO on Phone ROI (pres >= 0.78 -> Score Only, No Skeleton)"]
    D -->|"1-2 Hands"| E["Stage 3: YOHO v0.4 ONNX (9.12M FPN + DSNT) on Hand ROI"]
    E --> F["0-10 Comfort + 21-Joint Strain"]
    C -->|"Physical Lever Arm (65%)"| G["Grounded CoM Torque / Bilateral Merge"]
    F --> G
    B -->|"MediaPipe 2D 21/42-Joint Overlay"| H["Final Overlay + CoM Crosshair + Report"]
    G --> H
```

---

## Benchmarks (YOHO v0.4)

Trained on leakage-free contiguous 250-pose block splits of **FreiHAND** (20 base epochs @ 78,180 samples/epoch + 5 warm-start polish epochs @ 52,120 samples/epoch with sharp real-photo hard negatives). Evaluated on the **v0.4 wild-framing benchmark** (`±25°` tilt, `0.56–0.80×` scale, random shift, 55% 3D-perspective dark/bright-UI phone occlusion, and 10–12% hard negatives). **All regression metrics below measure agreement with the rule-based proxy formula (`src/ergonomics.py`), not correlation against human subjective ratings:**

| Metric | Val (Best, Epoch 25) | Unseen Test Split |
| :--- | :---: | :---: |
| **Parameters** | **9.12M** | **9.12M** |
| **Exported Model (Single-File FP32 ONNX)** | **35.37 MB** | **35.37 MB** |
| **Pure-CPU Latency (`onnxruntime`, zero PyTorch)** | **~10.8 ms / hand** | **~10.8 ms / hand** |
| **0–10 Overall MAE** | **0.674** | **0.676** |
| **0–10 Overall RMSE** | **0.879** | **0.884** |
| **CoM Torque Balance MAE (`com_balance`)** | **0.594** | **0.590** |
| **2D Keypoint MAE (normalized)** | **0.0274** | **0.0268** |
| **Rank Correlation (Spearman ρ)** | **0.840** | **0.833** |
| **Linear Correlation (Pearson r)** | **0.844** | **0.841** |
| **Non-Hand Presence Accuracy (in-domain)** | **1.000** | **1.000** |

*Note: `Non-Hand Presence Accuracy` is measured strictly on in-domain FreiHAND-derived negatives (not open-world scenes). Also note v0.3 (`0.579` Val MAE) was evaluated on a simpler centered, dark-glass-only validation split with no non-hand refusal samples. In practice, combining v0.4 with the 3-stage pipeline yields noticeably more reliable localization and non-hand filtering on real-world photos; a large-scale human-rated wild benchmark is not yet available.*

![YOHO v0.4 Training Curves](assets/training_curves_v0_4.png)

---

## 0–10 Ergonomic Comfort Scale

| Score Range | Ergonomic Level | Typical Biomechanical Characteristics |
| :--- | :--- | :--- |
| **8.0 – 10.0** | Very Comfortable | Near neutral functional hand posture, balanced device CoM, minimal joint torque |
| **6.0 – 7.9** | Comfortable | Mild active effort or slight CoM offset; acceptable for short-term holding |
| **4.0 – 5.9** | Mild-to-Moderate Discomfort | Noticeable top-heavy / cantilever overhang, pinky-shelf load, or wide thumb reach |
| **0.0 – 3.9** | High Strain Risk | Severe tipping torque, extreme thumb over-reach, or dorsal joint hyper-extension |

---

## Quick Start (Pure CPU — Zero PyTorch Required)

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

On first launch, `python -m src.app` automatically downloads `models/yoho_v0_4.onnx` (35.37 MB) from [GitHub Releases (`v0.4.0`)](https://github.com/feedseawave/YOHO/releases/tag/v0.4.0) (with automatic fallback to [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO)) and opens `http://127.0.0.1:7860`, where you can:
1. Evaluate single-hand or dual-hand photos with 0–10 sub-scores and green/amber/red 21/42-joint strain X-ray overlays;
2. Batch-evaluate folders of prototypes/participants and export an Excel/SPSS/R-ready CSV.

To specify a custom checkpoint path (backward-compatible with both v0.4 and v0.3 `.onnx` / `.pt` files):
```bash
python -m src.app --checkpoint path/to/yoho_v0_4.onnx
```

### Run the Pure-Browser Static Demo Locally

```bash
cd web_demo
python -m http.server 8000
# Open http://localhost:8000 (fetches yoho_v0_4.onnx from HF Hub and caches it locally)
```

---

## Few-Shot Lab Subjective Calibration (Optional)

Align the objective biomechanical baseline to your own lab participants' 0–10 subjective comfort ratings using 30–100 real lab photos (`lab_ratings.csv` with columns `image_path,subjective_score`):

```bash
python -m src.calibrate \
    --checkpoint models/yoho_v0_4.onnx \
    --csv lab_ratings.csv \
    --output lab_calibrator.json

python -m src.app \
    --checkpoint models/yoho_v0_4.onnx \
    --calibrator lab_calibrator.json
```

---

## Training from Scratch on Google Colab or Local GPU

Click the **Open in Colab** badge at the top (uses the self-contained `colab_train_and_demo.ipynb`), or run directly on a GPU machine:

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v4.sh
```

---

## Project Structure

```text
YOHO/
├── README.md                        # English documentation
├── README_ZH.md                     # Chinese documentation
├── LICENSE                          # MIT code license + FreiHAND weights notice
├── MODEL_CARD_HF.md                 # Hugging Face Model Card (pipeline_tag: keypoint-detection)
├── requirements.txt                 # Full GPU training dependencies
├── requirements-cpu.txt             # Lightweight CPU inference dependencies (no PyTorch)
├── colab_train_and_demo.ipynb       # Self-contained Google Colab v0.4 training notebook
├── web_demo/                        # 100% client-side onnxruntime-web WASM static demo
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── README.md                    # Hugging Face Static Space metadata
│   └── examples/                    # CC0 public-domain example images
├── assets/
│   ├── yoho_hero_showcase.jpg       # 4-panel CC0 showcase banner (1-hand, cantilever, 2-hand, refusal)
│   └── training_curves_v0_4.png     # 25-epoch training & validation curves
├── scripts/
│   ├── train_colab_v4.sh            # One-command v0.4 training + Test eval + ONNX export
│   ├── train_colab_v3.sh            # Legacy v0.3 training script
│   └── build_colab_notebook.py      # Notebook bundler script
├── src/
│   ├── ergonomics.py                # 0-10 biomechanical + CoM torque + dual-hand merge & sanity gate
│   ├── phone_aug.py                 # 3D-perspective bright/dark phone aug & real-photo hard negatives
│   ├── dataset.py                   # Leakage-free FreiHAND loader & wide-framing augmentations
│   ├── model.py                     # 9.12M ConvNeXt-Pico Spatial FPN + DSNT + hand_presence network
│   ├── train.py                     # AMP training with positive-masked MAE / 2D_MAE / PresAcc
│   ├── export_onnx.py               # Single-file 4-output FP32 ONNX exporter & CPU benchmark
│   ├── calibrate.py                 # Few-shot RidgeCV lab subjective calibrator
│   └── app.py                       # Gradio UI (3-stage hybrid pipeline, auto-download, batch CSV)
└── tests/
    └── test_pipeline.py             # Unit tests for biomechanics, dual-hand CoM, aug & notebook
```

---

## Known Physical Limitations

- **Heuristic Proxy Labels (Not Human Subjective Ratings)**: Training targets are computed by a hand-crafted biomechanical formula over 3D joint angles and synthetic phone geometry (`src/ergonomics.py`), with thresholds informed by general ergonomic resting-posture conventions rather than fitted to a human psychophysics study. Absolute scores should be treated as an interpretable baseline prior until calibrated via `src/calibrate.py`.
- **2D Uniform-Mass CoM Approximation**: Stage-2 CoM uses the center of the detected 2D `cell phone` / `remote` bounding box, assuming uniform mass distribution. It does not account for real internal mass asymmetry (e.g., heavy camera modules or batteries) or 3D perspective foreshortening.
- **Standalone Model Boundaries**: `yoho_v0_4.onnx` is trained on 32k FreiHAND bare-hand poses augmented with synthetic phones. If invoked completely standalone without MediaPipe, its `14×14` keypoint head is coarse on tilted/cropped wild grasps and its `hand_presence` head is not an open-world scene classifier. Always use the full 3-stage pipeline (`src/app.py` / `web_demo/`) for real-world photos.
- **Occluded Finger Compression & Suppression**: On straight-on vertical holds, fingers hidden behind the phone are estimated by MediaPipe and may compress slightly toward the visible edge. When a device is held under heavy occlusion (e.g., gloves or tight crop) so MediaPipe finds zero hand landmarks, YOHO intentionally hides the 2D skeleton and returns a visual-only score estimate (or rejects standalone phones without a visible supporting hand).
- **Monocular Contact-Force Ambiguity**: From a single 2D front-view RGB image, fingertips hovering 2–5 mm behind a phone bezel can look nearly identical to lightly resting fingers. Measuring hidden contact force requires multi-view capture or tactile pressure sensors.
- **Static Snapshot**: Evaluates instantaneous grasp kinematics and CoM overhang geometry; actual device mass (e.g., 150 g vs. 260 g) and cumulative fatigue over extended duration are not observable from a single frame.
- **Browser vs. Python Ensemble Parity**: The browser static demo runs YOHO visual scoring + 2D device CoM (`~380–620 ms` WASM on typical desktop CPUs), while the Python Gradio app defaults to sanity-gated `ensemble` (70% YOHO visual + 30% MediaPipe 3D angles + 2D device CoM). Set `mode="visual_only"` in Python to match the browser pipeline (minor rounding differences may remain due to browser canvas vs. OpenCV resizing).

---

## License & Citation

- **Source Code**: Released under the [MIT License](LICENSE).
- **YOHO Pretrained Weights** (`yoho_v0_4.onnx`, `yoho_v0_3.onnx`): Trained on **FreiHAND** (Zimmermann et al., *ICCV 2019*); strictly for **research / non-commercial use only**.
- **Third-Party Runtime Models**: Google MediaPipe `HandLandmarker` (`hand_landmarker.task`) and `EfficientDet-Lite0` (`efficientdet_lite0.tflite`) are redistributed under the **Apache 2.0 License** (see [LICENSE](LICENSE)).
- **Showcase Images**: All example photos in `assets/` and `web_demo/examples/` are sourced from **CC0 / Public Domain** photography.

```bibtex
@misc{yoho2026,
  title  = {YOHO (You Only Hold Once): Lightweight Single & Dual-Hand Grasp Ergonomics Evaluator},
  author = {feedseawave},
  year   = {2026},
  url    = {https://github.com/feedseawave/YOHO}
}

@inproceedings{zimmermann2019freihand,
  title     = {FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images},
  author    = {Zimmermann, Christian and Ceylan, Duygu and Yang, Jimei and Russell, Bryan and Argus, Max and Brox, Thomas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2019}
}

@article{lugaresi2019mediapipe,
  title   = {MediaPipe: A Framework for Building Perception Pipelines},
  author  = {Lugaresi, Camillo and Tang, Jiuqiang and Nash, Hadon and McClanahan, Chris and Uboweja, Esha and Hays, Michael and Zhang, Fan and Chang, Chuo-Ling and Yong, Ming Guang and Lee, Juhyun and Chang, Wan-Teh and Hua, Wei and Georg, Manfred and Grundmann, Matthias},
  journal = {arXiv preprint arXiv:1906.08172},
  year    = {2019}
}

@inproceedings{liu2022convnet,
  title     = {A ConvNet for the 2020s},
  author    = {Liu, Zhuang and Mao, Hanzi and Wu, Chao-Yuan and Feichtenhofer, Christoph and Darrell, Trevor and Xie, Saining},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}

@inproceedings{tan2020efficientdet,
  title     = {EfficientDet: Scalable and Efficient Object Detection},
  author    = {Tan, Mingxing and Pang, Ruoming and Le, Quoc V.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}

@article{nibali2018numerical,
  title   = {Numerical Coordinate Regression with Convolutional Neural Networks},
  author  = {Nibali, Aiden and He, Zhen and Morgan, Stuart and Prendergast, Luke},
  journal = {arXiv preprint arXiv:1801.07372},
  year    = {2018}
}
```
