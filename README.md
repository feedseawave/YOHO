# YOHO — You Only Hold Once

**Lightweight Single-Image Handheld Grasp Ergonomics Evaluator (0–10 Scale · 8.71M Params · ~10.7 ms CPU ONNX)**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Model Size](https://img.shields.io/badge/ONNX%20FP32-33.8%20MB%20(8.71M)-brightgreen.svg)](https://github.com/feedseawave/YOHO/releases/tag/v0.3.0)
[![CPU Latency](https://img.shields.io/badge/CPU%20Inference-~10.7%20ms%20(No%20PyTorch)-success.svg)](#quick-start-pure-cpu--zero-pytorch-required)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

**English** | [简体中文](README_ZH.md)

---

## Overview

**YOHO (You Only Hold Once)** is a pure-vision (non-LLM), CPU-friendly multi-task neural network built for **Human Factors & Ergonomics** research and industrial design teams to evaluate handheld device grip comfort (smartphones, controllers, mice, handheld tools) from a **single RGB photo**.

### Why YOHO?
Off-the-shelf hand pose detectors (such as MediaPipe) frequently **miss the hand completely or suffer 3D depth collapse** when a dark smartphone screen occludes 70–80% of the palm from a front view. Moreover, pure hand skeletons alone cannot perceive **Center-of-Mass (CoM) top-heavy or lateral cantilever tipping torque** when a user grips a device near its bottom or side edge.

YOHO solves both in a single **8.71M-parameter (`ConvNeXt-Pico`)** forward pass (**~10.7 ms/image on standard CPUs, zero PyTorch required via ONNX Runtime**):

- **0–10 Comfort Scoring & 5 Interpretable Biomechanical Sub-Scores**:
  1. **Thumb Strain (`thumb`)** — TMC/MCP abduction, flexion, hyper-extension, and cross-palm over-reach;
  2. **Four-Finger Posture (`finger_posture`)** — deviation from neutral functional resting ROM & dorsal hyper-extension;
  3. **Splay & Tendon Synergy (`splay_synergy`)** — inter-finger splay and ring/pinky divergence (*pinky-shelf* compensation);
  4. **Grip Arch (`grip_arch`)** — functional palm-closure and thumb-opposition envelope;
  5. **CoM Torque Balance (`com_balance`)** — portrait top-heavy overhang & landscape side-cantilever tipping torque.
- **Through-Occlusion 21-Joint X-Ray Overlay** — trained with physically grounded **Synthetic Portrait & Landscape Smartphone-Slab Occlusion**, ±55° hand rotation, and native left/right symmetry so it tracks occluded hand anatomy right behind dark smartphone screens.
- **Research-Ready Workflow** — Gradio web UI with single-photo diagnosis, batch CSV export (Excel / SPSS / R ready), MediaPipe 3D sanity-gated optional ensemble, and **30–100 photo few-shot lab subjective calibration** (`src/calibrate.py`).

---

## Architecture

```mermaid
flowchart LR
    A["Single RGB Photo"] --> B["Aspect-Preserving Letterbox (224x224)"]
    B --> C["ConvNeXt-Pico Backbone (8.71M total)"]
    C --> D["Shared 128-d Bottleneck"]
    D --> E["6 Comfort Scores (0-10) incl. CoM Torque"]
    D --> F["21-Joint Strain Heatmap (0-1)"]
    D --> G["21-Joint Through-Occlusion 2D X-Ray"]
    D --> H["Auxiliary 3D Hand Geometry (Train-Time Supervision)"]
    E --> I["Optional Few-Shot RidgeCV Subjective Calibration"]
```

---

## Benchmarks (YOHO v0.3)

Trained for 20 epochs on leakage-free contiguous 250-pose block splits of **FreiHAND** with online **65% portrait & landscape synthetic smartphone occlusion**, ±55° rotation, wide multi-scale framing, and 50% native L/R symmetry (`val` evaluated with 50% portrait + landscape phone occlusion on unseen pose blocks):

| Metric | YOHO v0.3 (`convnext_pico.d1_in1k`) |
| :--- | :---: |
| **Parameters** | **8.71M** |
| **Exported Model (Single-File FP32 ONNX)** | **33.77 MB** |
| **Pure-CPU Latency (`onnxruntime`, zero PyTorch)** | **10.68 ms / image (~94 FPS)** |
| **Best Val 0–10 Overall MAE** | **0.579** (Epoch 20: `0.582`) |
| **Val CoM Torque Balance MAE (`com_balance`)** | **0.551** |
| **Val Rank Correlation (Spearman ρ)** | **0.858** |
| **Val Linear Correlation (Pearson r)** | **0.860** |
| **Final Train / Val Loss** | `1.988` / `1.796` (zero overfitting) |

![YOHO v0.3 Training Curves](assets/training_curves_v0_3.png)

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

On first launch, `python -m src.app` automatically downloads `models/yoho_v0_3.onnx` (33.77 MB) from [GitHub Releases (`v0.3.0`)](https://github.com/feedseawave/YOHO/releases/tag/v0.3.0) (with automatic fallback to [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO)) and opens `http://127.0.0.1:7860`, where you can:
1. Evaluate single photos with 0–10 sub-scores and green/yellow/red 21-joint strain X-ray overlays;
2. Batch-evaluate folders of prototypes/participants and export an Excel/SPSS/R-ready CSV.

To specify a custom checkpoint path manually:
```bash
python -m src.app --checkpoint path/to/yoho_v0_3.onnx
```

---

## Few-Shot Lab Subjective Calibration (Optional)

Align the objective biomechanical baseline to your own lab participants' 0–10 subjective comfort ratings using 30–100 real lab photos (`lab_ratings.csv` with columns `image_path,subjective_score`):

```bash
python -m src.calibrate \
    --checkpoint models/yoho_v0_3.onnx \
    --csv lab_ratings.csv \
    --output lab_calibrator.json

python -m src.app \
    --checkpoint models/yoho_v0_3.onnx \
    --calibrator lab_calibrator.json
```

---

## Training from Scratch on Google Colab

Click the **Open in Colab** badge at the top (uses the self-contained `colab_train_and_demo.ipynb`), or run directly on a GPU machine:

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v3.sh
```

---

## Project Structure

```text
YOHO/
├── README.md                        # English documentation
├── README_ZH.md                     # Chinese documentation
├── LICENSE                          # MIT code license + FreiHAND weights notice
├── MODEL_CARD_HF.md                 # Hugging Face Model Card
├── requirements.txt                 # Full GPU training dependencies
├── requirements-cpu.txt             # Lightweight CPU inference dependencies (no PyTorch)
├── colab_train_and_demo.ipynb       # Self-contained Google Colab training notebook
├── assets/
│   └── training_curves_v0_3.png     # 20-epoch training & validation curves
├── scripts/
│   ├── train_colab_v3.sh            # One-command 20-epoch training + Test eval + ONNX export
│   └── build_colab_notebook.py      # Notebook bundler script
├── src/
│   ├── ergonomics.py                # 0-10 biomechanical + CoM torque engine & 3D sanity gate
│   ├── phone_aug.py                 # Synthetic portrait & landscape phone-slab occlusion
│   ├── dataset.py                   # Leakage-free FreiHAND loader & geometry augmentations
│   ├── model.py                     # 8.71M ConvNeXt-Pico multi-task network
│   ├── train.py                     # AMP training with MAE / CoM_MAE / Spearman tracking
│   ├── export_onnx.py               # Single-file FP32 ONNX exporter & CPU benchmark
│   ├── calibrate.py                 # Few-shot RidgeCV lab subjective calibrator
│   └── app.py                       # Gradio UI (auto-download ONNX, single & batch CSV)
└── tests/
    └── test_pipeline.py             # Unit tests for biomechanics, CoM torque & sanity gate
```

---

## Known Physical Limitations

- **Monocular Contact-Force Ambiguity**: From a single 2D front-view RGB image, fingertips hovering 2–5 mm behind a phone bezel can look nearly identical to lightly resting fingers. Measuring hidden contact force requires multi-view capture or tactile pressure sensors.
- **Static Snapshot**: Evaluates instantaneous grasp kinematics and CoM overhang geometry; actual device mass (e.g., 150 g vs. 260 g) and cumulative fatigue over extended duration are not observable from a single frame.

---

## License & Citation

- **Source Code**: Released under the [MIT License](LICENSE).
- **Pretrained Weights**: Checkpoints trained on **FreiHAND** (Zimmermann et al., *ICCV 2019*) inherit FreiHAND's terms of use and are strictly for **research / non-commercial use only**.

```bibtex
@misc{yoho2026,
  title  = {YOHO (You Only Hold Once): Lightweight Single-Image Handheld Grasp Ergonomics Evaluator},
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
```
