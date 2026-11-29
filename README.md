# YOHO — You Only Hold Once

**Lightweight Single-Image Handheld Grasp Ergonomics Evaluator (0–10 Scale · 8.71M Params · ~17 ms CPU ONNX)**

**English** | [简体中文](README_ZH.md)

---

## Overview

**YOHO (You Only Hold Once)** is a pure-vision (non-LLM), CPU-friendly multi-task neural network built for **Human Factors & Ergonomics** research and product design labs to evaluate handheld device grip comfort (smartphones, controllers, mice, handheld tools) from a **single RGB photo**.

### Why YOHO?
Off-the-shelf hand pose detectors (such as MediaPipe) frequently **miss the hand completely or suffer 3D depth collapse** when a dark smartphone screen occludes 70–80% of the palm from a front view. Moreover, pure hand skeletons alone cannot perceive **Center-of-Mass (CoM) top-heavy or lateral cantilever tipping torque** when a user grips a device near its bottom or side edge.

YOHO addresses both in a single **8.71M-parameter (`ConvNeXt-Pico`)** forward pass (**~15–21 ms on standard CPUs, zero PyTorch required via ONNX Runtime**):

- **0–10 Comfort Scoring & 5 Interpretable Biomechanical Sub-Scores**:
  1. **Thumb Strain (`thumb`)** — TMC/MCP abduction, flexion, hyper-extension, and cross-palm over-reach;
  2. **Four-Finger Posture (`finger_posture`)** — deviation from neutral functional resting ROM & dorsal hyper-extension;
  3. **Splay & Tendon Synergy (`splay_synergy`)** — inter-finger splay and ring/pinky divergence (*pinky-shelf* compensation);
  4. **Grip Arch (`grip_arch`)** — functional palm-closure and thumb-opposition envelope;
  5. **CoM Torque Balance (`com_balance`)** — portrait top-heavy overhang & landscape side-cantilever tipping torque.
- **Through-Occlusion 21-Joint X-Ray Overlay** — trained with physically grounded **Synthetic Portrait & Landscape Smartphone-Slab Occlusion**, ±55° hand rotation, and native left/right symmetry so it tracks occluded hand anatomy right behind a dark smartphone screen.
- **Lab-Ready Workflow** — Gradio web UI with single-photo diagnosis, batch CSV export (Excel / SPSS / R ready), MediaPipe 3D sanity-gated optional ensemble, and **30–100 photo few-shot lab subjective calibration** (`src/calibrate.py`).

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
python -m src.app --checkpoint models/yoho_v0_3.onnx
```

Open `http://127.0.0.1:7860` to:
1. Evaluate single photos with 0–10 sub-scores and green/yellow/red 21-joint strain overlays;
2. Batch-evaluate folders of prototypes/participants and download an Excel/SPSS/R-ready CSV.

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

## Training on Google Colab

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
bash scripts/train_colab_v3.sh
```

Or open `colab_train_and_demo.ipynb` directly in Google Colab (GPU runtime).

---

## Project Structure

```text
YOHO/
├── README.md                        # English documentation
├── README_ZH.md                     # Chinese documentation
├── LICENSE                          # MIT code license + FreiHAND weights notice
├── MODEL_CARD_HF.md                 # Hugging Face Model Card template
├── requirements.txt                 # Full GPU training dependencies
├── requirements-cpu.txt             # Lightweight CPU inference dependencies (no PyTorch)
├── colab_train_and_demo.ipynb       # Self-contained Google Colab training notebook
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
│   └── app.py                       # Gradio UI (ONNX / PyTorch, single & batch CSV)
└── tests/
    └── test_pipeline.py             # Unit tests for biomechanics, CoM torque & sanity gate
```

---

## Known Physical Limitations

- **Monocular Contact-Force Ambiguity**: From a single 2D front-view RGB image, fingertips hovering 2–5 mm behind a phone bezel can look nearly identical to lightly resting fingers. Measuring hidden contact force requires multi-view capture or tactile pressure sensors.
- **Static Snapshot**: Evaluates instantaneous grasp kinematics and CoM overhang geometry; actual device mass (e.g., 150 g vs. 260 g) and cumulative fatigue over extended duration are not observable from a single frame.

## License & Citation

- **Source Code**: Released under the [MIT License](LICENSE).
- **Pretrained Weights**: Checkpoints trained on **FreiHAND** (Zimmermann et al., *ICCV 2019*) inherit FreiHAND's terms of use and are strictly for **research / non-commercial use only**.
