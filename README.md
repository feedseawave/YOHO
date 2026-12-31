# YOHO — You Only Hold Once

**100% Pure-ONNX Musculoskeletal Grasp Mechanics Evaluator (Exact-BPP 23-DoF × 39-Muscle MyoHand `%MVC` · 5-Finger Contact · 3D Gravity Pitch · 3CC-r Dynamic Fatigue · Interactive Mass-Discomfort Bar)**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Pure--ONNX%20WebGPU%20%2F%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Pure ONNX](https://img.shields.io/badge/Runtime-100%25%20Pure%20ONNX-brightgreen.svg)](#architecture-100-pure-onnx)
[![CPU Latency](https://img.shields.io/badge/Desktop%20CPU-~65--120%20ms%20End--to--End-success.svg)](#quick-start-pure-cpu--zero-pytorch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

**English** | [简体中文](README_ZH.md)

![YOHO v2.0 Multi-Source Training & Validation Curves](assets/training_curves_v2_0.png)

---

## Overview

**YOHO (You Only Hold Once) v2.0** is a pure-vision (non-LLM), CPU- and browser-native musculoskeletal ergonomics engine designed for **Human Factors, UX Research, and Industrial Design** teams to evaluate handheld device grip mechanics (smartphones, gamepads, mice, handheld tools) from a **single RGB photo or live webcam stream** — supporting **single-hand (21 joints)** and **dual-hand (42 joints)** grasps with **100% self-trained ONNX models** and **zero PyTorch or external pose SDK dependencies**.

> **Try it instantly with zero installation:** Open the [YOHO v2.0 Live Browser Demo](https://huggingface.co/spaces/feedseawave/YOHO) — powered exclusively by `onnxruntime-web` (**WebGPU** with automatic **WASM SIMD** fallback), **real-time Live Webcam tracking**, a persistent top-right **Runtime Telemetry HUD** (`WebGPU/WASM · FPS · ms · 59.0 MB`), and our browser-native Exact-BPP MyoHand 39-muscle QP solver. Every photo and camera frame stays **100% locally in your browser** (zero server uploads).

### What's New in YOHO v2.0?

1. **Class-Decoupled Open-World Stage-1 Detector (`yoho_det.onnx`, `4.58M` params / `17.51 MB`, 10-col)**:
   - Upgrades Stage 1 to **class-decoupled `4×C` regression** (`[hand(5), device(5)]`) with per-class Top-K assignment and non-zero zero-IoU GIoU gradients so concentric hand + device grasps receive simultaneous gradients without box fighting.
   - Trained on **111,750** multi-scale images (COCO-WholeBody + COCO `cell phone/remote/mouse` + 32k open-world negatives + FreiHAND 3D-phone macro close-ups + 16k occluded DexYCB-MV grasps).
   - Under strict deployment-faithful evaluation (exact NMS + `max_hands=2` + 1-to-1 `IoU>=0.50` + positive-image FP penalty across `5,592` val images): **`dev_F1 = 0.844` (`AP50 = 0.809`)**, **`hand_F1 = 0.750` (`Prec = 88.4%`, `AP50 = 0.643`)**, and **`98.5%`** open-world negative refusal (`15.9 ms` CPU).
2. **Occluded 3D Refinement, 5-Finger Contact & 3D Gravity Pitch (`yoho_biomech.onnx`, `10.83M` params / `41.44 MB`)**:
   - Adds **2D-Aligned Residual 3D Refinement**, **5-Finger Object Contact (`finger_contact [5]`)**, and **3D Gravity Viewing Pitch (`gravity_pitch [2]`)** on top of `ConvNeXt-Pico + 64×64 FPN + 512-bin SimCC`, with FP32 SimCC decode under mixed precision and `.detach()` gradient isolation.
   - Trained cleanly with **zero split leakage** across **FreiHAND (strictly contiguous 8-camera-aligned split)**, **COCO-WholeBody (`is_val=True` clean human-GT validation)**, and **DexYCB-MV** (`pyxploiter/HandMvNet-DexYCB-MV`, `CC BY-NC 4.0`, `30,000` train / `2,402` val / `4,000` test real occluded multi-view RGB-D grasps — streamed in pure MIT code with zero GPLv3 toolkit code and zero MANO `.pkl`).
   - Achieves **`7.85 mm`** 3D `PA-MPJPE` on strictly unseen 8-camera FreiHAND test, **`7.22 mm`** occluded 3D `PA-MPJPE` + **`92.5%` 5-Finger Contact F1** + **`0.98°` Gravity Pitch MAE** on DexYCB-MV S0 unseen sequences, and **`100.0%` hand detection / `100.0%` negative refusal / `4.57 px` EPE** in true **End-to-End Stage-1 → Stage-2 Full-Image Evaluation** (zero Oracle GT crop boxes).
3. **Exact Active-Set BPP 23-DoF × 39-Muscle MyoHand Solver + Contact-Modulated 3D Pitch Physics & 3CC-r Dynamic Fatigue (`src/biomechanics.py` & `web_demo/myohand_solver.js`)**:
   - Replaces v1.0's 24-step PGD with **Exact Active-Set Block Principal Pivoting (BPP)** (`KKT = 9.71e-17` in 2–5 pivots, `0.000%` Python ↔ Browser JS parity) and **Gram-Schmidt orthonormal palm frames** with collinear degeneracy gating.
   - Uses exact **23-DoF × 39-Muscle** anatomical parameters from **MyoSuite / `myo_sim` (`myohand_r`, Apache 2.0)** / **OpenSim MoBL-ARMS** (Holzbaur et al., 2005; Saul et al., 2015) to solve **Crowninshield & Brand (1981)** bounded minimum-fatigue recruitment ($\min \sum w_i a_i^2$, $a_i \in [0, 1]$), modulated dynamically by v2.0 **5-finger object contact** (Newton-conserved clamping distribution) and **3D viewing pitch** (*Desk Flat `+15°`*, *Seated `+55°`*, *Upright `+90°`*, *Lying Overhead `-65°`*).
   - Leads directly with SI and physiological quantities (**Peak `%MVC`**, **6 anatomical muscle groups** vs. `15% MVC` Rohmert limit, **Tipping Torque `N·m`**, **Lever Arm `mm`**, **Anti-Slip Clamp `N`**, **3CC-r Dynamic Fatigue & `30×` Rest Recovery**, and an interactive **`60–650 g` Green / Amber / Red Mass-Discomfort Bar** at 60 FPS).
4. **Zero-Shot Benchmark on Public Forearm HD-sEMG (`PhysioNet Hyser v2.0.0`, `N = 10` Public Recordings, Leakage-Free)**:
   - Reproducibly benchmarked (`scripts/bench_semg_validation.py`) with **zero parameters fitted to EMG**, strictly independent `mvc_dataset` force + sEMG calibration (zero test-sequence quantile leakage), and fixture-faithful 15-DoF flexion/extension equilibrium on `10` subjects (`subject01`–`subject10`, `4,860` frames) from [PhysioNet Hyser v2.0.0](https://doi.org/10.13026/hxan-pe94) (`ODC-By v1.0`, Jiang et al., *IEEE TNSRE* 2021): **Median $\rho = 0.630$** (`FD+FP` volar flexors, beats naive sum `7/10`), **Median $\rho = 0.570$** (`ED+EP` dorsal extensors, beats naive sum `8/10`), **Median $\rho = 0.658$** (total forearm effort), **Median $\rho = 0.747$** (flexor–extensor balance), and **strict bidirectional compartment selectivity on `8/10` subjects (`10/10` volar flexor)**.

---

## Architecture (100% Pure ONNX)

```mermaid
flowchart LR
    A["Single RGB Photo / Live Webcam"] --> B["Stage 1: yoho_det.onnx (4.58M Class-Decoupled BiFPN, 384x384, 10-col)"]
    B --> C{"Verified Hands?"}
    C -->|"0 Hands (or Standalone Device Only)"| R["Clean Hard Refusal (0 Skeletons)"]
    C -->|"1-2 Hand Crops (1.80x Context)"| D["Stage 2: yoho_biomech.onnx (10.83M ConvNeXt-Pico + 512-Bin SimCC + v2.0 Heads)"]
    D --> E{"Second-Stage hand_presence >= 0.48?"}
    E -->|"No"| R
    E -->|"Yes"| F["Sub-Pixel 2D + Refined 3D + 5-Finger Contact + 3D Pitch + Neural %MVC"]
    B -->|"Device Box + User Mass (g) & CoM Shift"| G["Stage 3: Exact-BPP 23-DoF x 39-Muscle MyoHand QP & 3CC-r Fatigue"]
    F --> G
    G --> H["Peak %MVC + 6-Group %MVC + N·m/mm/N + Contact Pills + Mass Bar + Strain X-Ray"]
```

---

## Leakage-Free Multi-Suite Benchmarks (YOHO v2.0)

All YOHO v2.0 benchmarks eliminate cross-view leakage, validation teacher contamination, and oracle GT crop assumptions (full JSON in [assets/metrics_v2.json](assets/metrics_v2.json)).

> **Label Provenance:** All 0–10 comfort targets and `%MVC` labels are **deterministic musculoskeletal simulation outputs** computed from 3D hand kinematics, Newtonian rigid-body torque balance, and MyoHand/MoBL-ARMS anatomical tables (`src/biomechanics.py`) — **not human subjective ratings or EMG recordings**. Use `src/calibrate.py` (`GroupKFold` RidgeCV) with 30–100 lab participant ratings to calibrate to real user perception.

| Benchmark Suite (Zero Leakage) | Metric | **YOHO v2.0 (Pure ONNX + Exact-BPP)** | Protocol / Honesty Notes |
| :--- | :--- | :---: | :--- |
| **Model Footprint (FP32 ONNX)** | `yoho_det` + `yoho_biomech` | **`17.51 MB` + `41.44 MB` (`59.0 MB`)** | Also hosted as unfused PyTorch `.safetensors` (`0` path leaks) |
| **Stage-1 Detector Val (`5,592` imgs)** | **Hand F1 / Prec / AP50** | **`0.750` / `88.4%` / `0.643`** | Exact deployment NMS + `max_hands=2` + 1-to-1 `IoU>=0.50` + pos-FP penalty |
| **Stage-1 Detector Val (`5,592` imgs)** | **Device F1 / Prec / AP50** | **`0.844` / `87.2%` / `0.809`** | Class-decoupled 10-col `[hand(5), device(5)]` |
| **Stage-1 Detector Val (`5,592` imgs)** | **Open-World Negative Refusal** | **`98.5%`** | COCO non-hand & standalone device scenes |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **3D `PA-MPJPE` (mm)** | **`7.85 mm`** | Strictly contiguous 8-camera block split (`0` cross-view leaks) |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **512-Bin SimCC 2D MAE (norm.)** | **`0.0176`** | Sub-pixel 21-joint coordinate classification |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **Overall MAE (`ρ` / `r`)** | **`0.593` (`0.896` / `0.896`)** | CoM Balance MAE = `0.582`; Presence Acc = **`99.97%`** |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **6-Group Exact-BPP `%MVC` MAE** | **`8.44%`** | Exact-BPP (`KKT ~ 1e-16`) targets |
| **COCO-WholeBody Wild Val Clean** | **2D SimCC MAE / Presence Acc** | **`0.0395` / `99.19%`** | Pure human GT (`is_val=True`, zero teacher overwrite) |
| **COCO-WholeBody Wild Val Clean** | **3D `PA-MPJPE` / `%MVC` MAE** | **`8.27 mm` / `12.75%`** | Evaluated on teacher-verified subset (`ergo_eval_coverage = 37.8%`) |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **Occluded 3D `PA-MPJPE` / 2D MAE** | **`7.22 mm` / `0.0242`** | Standard DexYCB S0 unseen-sequence split (`Presence = 99.98%`) |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **5-Finger Contact F1 (`P` / `R`)** | **`92.5%` (`91.7%` / `93.3%`)** | Grasp object segmentation + 3D proximity supervision |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **3D Gravity Viewing Pitch MAE** | **`0.98°`** | Calibrated tabletop camera elevations `[29.4°–90.0°]` |
| **True End-to-End Full-Image (`500`+`100`)** | **Hand Det / Neg Refusal** | **`100.0%` / `100.0%`** | Stage-1 ONNX → Stage-2 ONNX (zero Oracle GT crop boxes) |
| **True End-to-End Full-Image (`500`+`100`)** | **Palm-Norm 2D EPE / Pixel EPE** | **`0.1058` / `4.57 px`** | Mean predicted box IoU = `0.609` |

### Public Forearm HD-sEMG Solver Benchmark (PhysioNet Hyser v2.0.0, Zero-Shot & Leakage-Free)

To verify that YOHO's Exact-BPP `23-DoF × 39-Muscle` static-equilibrium QP solver (`src/biomechanics.py`) predicts physiologically realistic forearm muscle recruitment rather than arbitrary heuristics, we benchmarked the untouched solver **zero-shot (zero parameters fitted to EMG, no new human data collected)** on `10` public recordings (`subject01`–`subject10`, `random_sample1`, `25 s` @ `20 Hz`, `4,860` frames) from the open-access [PhysioNet Hyser dataset](https://doi.org/10.13026/hxan-pe94) (`ODC-By v1.0`, Jiang et al., *IEEE TNSRE* 2021; 256-ch forearm HD-sEMG `128`-ch volar `FD+FP` + `128`-ch dorsal `ED+EP` with synchronized 5-finger force transducers). Both finger forces and HD-sEMG resting floors / `100% MVC` denominators are calibrated strictly from independent `mvc_dataset` trials (zero test-sequence quantiles), evaluated on the `15` measured flexion/extension DoFs matching Hyser's mechanically restrained wrist/finger-slot rig, with a fixed physiological `100 ms` Electromechanical Delay (Cavanagh & Komi, 1979; raw `0 ms` unshifted values also reported).

| Metric (Public PhysioNet Hyser Dataset, `N = 10`, `4,860` Frames) | Median | Mean ± SD | Range | Paired Baseline / Selectivity |
| :--- | :---: | :---: | :---: | :--- |
| **Extrinsic Flexors vs. Volar 128-ch `FD+FP` (Spearman $\rho$)** | **`0.630`** | `0.633 ± 0.121` | `[0.456, 0.822]` | Beats naive force sum on **`7/10`** (`med 0.602`; `0 ms`: `0.555`) |
| **Extrinsic Flexors vs. Volar 128-ch `FD+FP` (Pearson $r$)** | **`0.667`** | `0.636 ± 0.180` | `[0.314, 0.936]` | Physiological `%MVC` calibrated via independent `mvc_dataset` |
| **Extrinsic Extensors vs. Dorsal 128-ch `ED+EP` (Spearman $\rho$)** | **`0.570`** | `0.499 ± 0.213` | `[0.122, 0.695]` | Beats naive force sum on **`8/10`** (`med 0.563`; Pearson `med 0.608`) |
| **Total Forearm Effort vs. 256-ch HD-sEMG (Spearman $\rho$)** | **`0.658`** | `0.605 ± 0.116` | `[0.388, 0.722]` | Raw `0 ms` unshifted median: `0.559` |
| **Flexor–Extensor Directional Balance (Spearman $\rho$)** | **`0.747`** | `0.690 ± 0.155` | `[0.304, 0.820]` | Causal active gate (`||F|| >= 5.0 N`, zero future quantiles) |
| **Cross-Compartment (`Flex→ED+EP` / `Ext→FD+FP`)** | **`0.246` / `0.117`** | `0.250` / `0.097` | — | **`10/10`** volar flexor selective; **`8/10`** strict bidirectional (`S05, S08` flexion-dominated) |

> **Scope & Honesty Note:** This benchmark evaluates the **biomechanical force-to-muscle QP solver (`src/biomechanics.py`)** on existing open-access isometric finger-force + forearm HD-sEMG recordings from PhysioNet Hyser (no new human-subject experiments were conducted by YOHO). It does **not** directly validate the monocular RGB pose-to-contact-force inference stage during free-hand smartphone holds, where hidden contact forces behind the bezel remain unobservable from a single camera view. Reproduce locally via `python scripts/bench_semg_validation.py` (full per-subject table in [assets/semg_validation_hyser.json](assets/semg_validation_hyser.json)).

![Public PhysioNet Hyser HD-sEMG Zero-Shot Benchmark](assets/semg_validation_hyser.png)

---

## Musculoskeletal Output Dimensions

1. **Newtonian Rigid-Body Mechanics (Contact & 3D-Pitch Coupled)**:
   - **Tipping Torque ($\tau$, `N·m`)**: gravitational overturning moment $\tau = m_{\text{eff}} g d_\perp$ (with bilateral counterbalance for dual-hand holds);
   - **CoM Lever Arm ($d_\perp$, `mm`)**: effective offset between device center-of-mass (including hardware CoM shift) and palm grip center;
   - **Anti-Slip Clamp Force ($F_{\text{grip}}$, `N`)**: minimum normal grip force required to prevent sliding & tipping ($\mu = 0.55$, safety factor $1.45$), distributed across fingers via v2.0 `finger_contact` weights with exact Newtonian force conservation;
   - **Peak Muscle Recruitment (`%MVC`)**: peak static contraction across the 39 MyoHand muscles compared against Rohmert sustained-load thresholds (`~15% MVC`).
2. **6 Anatomical MyoHand Muscle Groups (`%MVC`)**:
   - *Thenar & Thumb Base* (`OP / APL / EPB`)
   - *Thumb Pinch & Reach* (`FPL / EPL`)
   - *Index & Arch Intrinsics* (`RI2 / LU_RB2-3 / UI_UB2-3 / RI3`)
   - *Extrinsic Finger Flexors* (`FDS2-5 / FDP2-5`)
   - *Pinky & Hypothenar Shelf* (`UI_UB5 / LU_RB5 / RI5 / FDS5 / EDM`)
   - *Wrist Stabilizers* (`ECRL / ECRB / ECU / FCR / FCU / PL / PT / PQ`)
3. **Multi-Factor Discomfort Alert & Live Mass Tolerance Budget (`60–650 g`)**:
   - Flags **Potential Discomfort Risk** when `>= 2` objective physical criteria cross sustained-hold limits (`>15% MVC`, `>0.045 N·m` torque, `>5.0 N` clamp, or `>58%` joint ROM load) or any single indicator enters severe overload (`>28% MVC`, `>0.085 N·m`, `>9.5 N`);
   - Automatically sweeps `60–650 g` (`< 2 ms`) to paint the exact **Sustained Safe (Green) → Elevated Load (Amber) → Discomfort Onset (Red)** mass budget right onto the interactive slider bar.

---

## Quick Start (Pure CPU — Zero PyTorch)

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

On first launch, `python -m src.app` automatically downloads and SHA-256 verifies `models/yoho_det.onnx` (`17.51 MB`) and `models/yoho_biomech.onnx` (`41.44 MB`) from [Hugging Face Hub (`feedseawave/YOHO`)](https://huggingface.co/feedseawave/YOHO) (with automatic fallback to [GitHub Releases (`v2.0.0`)](https://github.com/feedseawave/YOHO/releases/tag/v2.0.0), which also hosts unfused PyTorch `.safetensors` weights) and opens `http://127.0.0.1:7860`.

### Run the Pure-Browser Static Demo Locally

```bash
cd web_demo
python -m http.server 8000
# Open http://localhost:8000 (fetches yoho_det.onnx + yoho_biomech.onnx from HF Hub and caches them locally)
```

---

## Few-Shot Lab Subjective Calibration (Optional)

Align the MyoHand biomechanical baseline to your own lab participants' 0–10 subjective comfort ratings using 30–100 lab photos (`lab_ratings.csv` with required columns `image_path,subjective_score,subject_id` for leakage-free `GroupKFold` CV):

```bash
python -m src.calibrate \
    --checkpoint models/yoho_biomech.onnx \
    --csv lab_ratings.csv \
    --output lab_calibrator.json

python -m src.app \
    --checkpoint models/yoho_biomech.onnx \
    --calibrator lab_calibrator.json
```

---

## Training from Scratch (FreiHAND + COCO-WholeBody + DexYCB-MV)

Run the unified YOHO v2.0 multi-dataset preparation, offline 3D/MyoHand distillation, DexYCB-MV streaming extraction, Stage-1 class-decoupled detector training, Stage-2 SimCC + 3D + contact + pitch training, 4-suite + end-to-end evaluation, and ONNX + Safetensors export pipeline on a single GPU (T4 / L4 / A100 / H100):

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements.txt
python scripts/train_v2.py --data-root /content/data --output-dir /content/yoho_v2_out --stage all
```

Or click the **Open in Colab** badge at the top to launch the self-contained [colab_train_and_demo.ipynb](colab_train_and_demo.ipynb).

---

## Project Structure

```text
YOHO/
├── README.md                        # English documentation
├── README_ZH.md                     # Chinese documentation
├── LICENSE                          # MIT code license + Apache-2.0 MyoHand + Research weights notice
├── MODEL_CARD_HF.md                 # Hugging Face Model Card (v2.0.0)
├── requirements.txt                 # Full GPU training dependencies
├── requirements-cpu.txt             # Lightweight CPU inference dependencies (zero PyTorch)
├── colab_train_and_demo.ipynb       # Self-contained Google Colab v2.0 notebook
├── web_demo/                        # 100% client-side pure-ONNX WebGPU/WASM + MyoHand JS static demo
│   ├── index.html
│   ├── style.css
│   ├── app.js                       # Pure onnxruntime-web 2-stage inference, v2.0 contact/pitch & 60 FPS solver
│   ├── myohand_solver.js            # 1-to-1 Exact-BPP browser port of the 23-DoF x 39-Muscle MyoHand QP solver
│   ├── README.md                    # Hugging Face Static Space metadata
│   └── examples/                    # CC0 public-domain example images
├── assets/
│   ├── training_curves_v2_0.png     # 14-epoch Stage-1 + 16-epoch Stage-2 v2.0 validation curves
│   ├── metrics_v2.json              # Full leakage-free 4-suite + end-to-end v2.0 metrics & SHA-256 digests
│   ├── semg_validation_hyser.png    # N=10 public PhysioNet Hyser HD-sEMG zero-shot validation plot
│   └── semg_validation_hyser.json   # Per-subject & cohort Hyser HD-sEMG benchmark metrics
├── scripts/
│   ├── train_v2.py                  # Unified YOHO v2.0 multi-source training, 4-suite + E2E eval & export
│   ├── eval_end_to_end.py           # True Stage-1 -> Stage-2 full-image evaluator (zero Oracle GT boxes)
│   ├── bench_semg_validation.py     # Reproducible PhysioNet Hyser 256-ch HD-sEMG zero-shot benchmark
│   ├── h100_train_v1.py             # Shared dataset indexing, wild COCO distillation & Stage-1 training engine
│   └── build_colab_notebook.py      # Notebook bundler script
├── src/
│   ├── biomechanics.py              # Exact-BPP 23-DoF x 39-Muscle MyoHand equilibrium, contact & 3CC-r engine
│   ├── ergonomics.py                # Unified ergonomics API delegating to biomechanics.py
│   ├── inference_utils.py           # Pure NumPy/OpenCV geometry helpers (v1.0 6-col & v2.0 10-col decoder)
│   ├── detector.py                  # Stage-1 4.58M Class-Decoupled MobileNetV3-Large + BiFPN QFL+GIoU detector
│   ├── model.py                     # Stage-2 10.83M ConvNeXt-Pico + 512-Bin SimCC + 3D + Contact + Pitch net
│   ├── datasets_v2.py               # Pure-MIT DexYCB/ContactPose unified v2.0 manifest loader
│   ├── phone_aug.py                 # 3D-perspective bright/dark phone synthesis & open-world hard negatives
│   ├── dataset.py                   # Leakage-free 8-cam FreiHAND + SHA-256-verified MyoHand cache loader
│   ├── train.py                     # Standalone Stage-2 training entrypoint
│   ├── export_onnx.py               # Single-file FP32 ONNX + Safetensors exporter with path-leak privacy guard
│   ├── calibrate.py                 # Subject-disjoint GroupKFold RidgeCV lab subjective calibrator
│   └── app.py                       # Gradio UI & Pure-ONNX/Safetensors predictor with SHA-256 verification
└── tests/
    ├── test_pipeline.py             # Unit tests for MyoHand 23x39 mechanics, geometry & notebook validity
    ├── test_audit_fixes.py          # Regression suite covering all 16 ML/biomechanics fixes & Python<->JS parity
    └── test_security_and_web.py     # SRI/CSP, ONNX privacy stripper, SHA-256 & repo hygiene tests
```

---

## Known Physical Limitations

- **Quasi-Static Simulation vs. In-Vivo EMG / Subjective Ratings**: `%MVC` values are solved from a quasi-static minimum-fatigue optimization model using population-average OpenSim MoBL-ARMS / MyoHand parameters (right-hand geometry mirrored for left hands). They are physically grounded biomechanical estimates — not direct surface-EMG measurements or human psychophysical comfort ratings. Calibrate with `src/calibrate.py` when predicting subjective human scores.
- **2D Uniform-Mass & Viewing Pitch Scope**: By default, the device CoM is placed at the detected 2D bounding-box center with `200 g` nominal mass, while the v2.0 pitch head is supervised on calibrated tabletop camera elevations `[29.4°–90.0°]`. Heavy top camera bumps, dense bottom batteries, or supine overhead use (`-65°`) should be modeled using the **Device Mass (`g`)**, **Hardware CoM Shift (`%`)**, and **Viewing Pitch (`°`)** controls.
- **Monocular Contact-Force Ambiguity & Heavy Backlit Silhouettes**: From a single front-view RGB image, fingers hovering a few millimeters behind a bezel look similar to lightly resting fingers, and pitch-black backlit silhouettes with no visible hand texture may be refused by the detector.
- **Closely Overlapping Hands**: When two hands heavily overlap in pixel space (e.g., tightly interlaced fingers), single-frame NMS may merge them into a single hand candidate.
- **Static Snapshot vs. Live 3CC-r Fatigue**: Single-photo analysis estimates instantaneous mechanics plus a 5-minute 3CC-r remaining-capacity projection under constant hold; real-time fatigue accumulation and `30×` hyperemic rest recovery are tracked dynamically in **Live Webcam** mode using population-average hand/grip 3CC-r rate constants (`F=0.0146/s`, `R=0.0022/s`, `r=30`), not individualized physiological testing.

---

## License & Citation

- **Source Code**: Released under the [MIT License](LICENSE).
- **YOHO v2.0 Pretrained Weights** (`yoho_det.onnx`, `yoho_biomech.onnx`, `yoho_det.safetensors`, `yoho_biomech.safetensors`): Trained on **FreiHAND** (Zimmermann et al., *ICCV 2019*), **COCO-WholeBody v1.0** (Jin et al., *ECCV 2020*), and **DexYCB** (Chao et al., *CVPR 2021*, `CC BY-NC 4.0`); strictly for **research / non-commercial use only**.
- **Anatomical Tables & Backbones**: MyoHand 23-DoF × 39-Muscle tables from `myohub/myo_sim` (OpenSim MoBL-ARMS) and `timm` backbones are used under the **Apache 2.0 License** (see [LICENSE](LICENSE)).
- **Showcase Images**: All example photos in `assets/` and `web_demo/examples/` are sourced from **CC0 1.0 Public Domain** photography.

```bibtex
@misc{yoho2026,
  title  = {YOHO (You Only Hold Once) v2.0: Pure-ONNX Musculoskeletal Grasp Ergonomics Evaluator},
  author = {feedseawave},
  year   = {2026},
  url    = {https://github.com/feedseawave/YOHO}
}

@inproceedings{chao2021dexycb,
  title     = {DexYCB: A Benchmark for Capturing Hand Grasping of Objects},
  author    = {Chao, Yu-Wei and Yang, Wei and Xiang, Yu and Molchanov, Pavlo and Handa, Ankur and Tremblay, Jonathan and Narang, Yashraj S. and Van Wyk, Karl and Iqbal, Umar and Birchfield, Stan and Kautz, Jan and Fox, Dieter},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2021}
}

@inproceedings{zimmermann2019freihand,
  title     = {FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images},
  author    = {Zimmermann, Christian and Ceylan, Duygu and Yang, Jimei and Russell, Bryan and Argus, Max and Brox, Thomas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2019}
}

@inproceedings{jin2020wholebody,
  title     = {Whole-Body Human Pose Estimation in the Wild},
  author    = {Jin, Sheng and Xu, Lumin and Xu, Jin and Wang, Can and Liu, Wentao and Qian, Chen and Ouyang, Wanli and Luo, Ping},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2020}
}

@inproceedings{caggiano2022myosuite,
  title     = {MyoSuite -- A Contact-Rich Simulation Suite for Musculoskeletal Motor Control},
  author    = {Caggiano, Vittorio and Wang, Huawei and Durandau, Guillaume and Sartori, Massimo and Kumar, Vikash},
  booktitle = {Learning for Dynamics and Control Conference (L4DC)},
  year      = {2022}
}

@article{holzbaur2005model,
  title   = {A Model of the Upper Extremity for Simulating Musculoskeletal Surgery and Analyzing Neuromuscular Control},
  author  = {Holzbaur, Katherine R. S. and Murray, Wendy M. and Delp, Scott L.},
  journal = {Annals of Biomedical Engineering},
  volume  = {33},
  number  = {6},
  pages   = {829--840},
  year    = {2005}
}

@article{crowninshield1981physiologically,
  title   = {A Physiologically Based Criterion of Muscle Force Prediction in Locomotion},
  author  = {Crowninshield, Roy D. and Brand, Richard A.},
  journal = {Journal of Biomechanics},
  volume  = {14},
  number  = {11},
  pages   = {793--801},
  year    = {1981}
}

@inproceedings{li2022simcc,
  title     = {SimCC: A Simple Coordinate Classification Perspective for Human Pose Estimation},
  author    = {Li, Yanjie and Yang, Sen and Liu, Peidong and Zhang, Shoukui and Wang, Yunxiao and Wang, Zhicheng and Yang, Wankou and Xia, Shu-Tao},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2022}
}

@inproceedings{liu2022convnet,
  title     = {A ConvNet for the 2020s},
  author    = {Liu, Zhuang and Mao, Hanzi and Wu, Chao-Yuan and Feichtenhofer, Christoph and Darrell, Trevor and Xie, Saining},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}

@article{jiang2021hyser,
  title   = {Open Access Dataset, Toolbox and Benchmark Processing Results of High-Density Surface Electromyogram Recordings},
  author  = {Jiang, Xinyu and Liu, Xiangyu and Fan, Jiahao and Ye, Xinming and Dai, Chenyun and Clancy, Edward A. and Akay, Metin and Chen, Wei},
  journal = {IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  volume  = {29},
  pages   = {1035--1046},
  year    = {2021},
  doi     = {10.1109/TNSRE.2021.3082551}
}

@article{xia2008theoretical,
  title   = {A Theoretical Approach for Modeling Peripheral Muscle Fatigue and Recovery},
  author  = {Xia, Ting and Frey-Law, Laura A.},
  journal = {Journal of Biomechanics},
  volume  = {41},
  number  = {14},
  pages   = {3046--3052},
  year    = {2008}
}

@article{looft2018modeling,
  title   = {Modeling Rest Recovery in the Three-Compartment Muscle Fatigue Model},
  author  = {Looft, John M. and Herkert, Nicholas and Frey-Law, Laura},
  journal = {Journal of Biomechanics},
  volume  = {71},
  pages   = {181--187},
  year    = {2018}
}
```
