# YOHO — You Only Hold Once

**100% Pure-ONNX Musculoskeletal Grasp Mechanics Evaluator (Zero MediaPipe · 23-DoF × 39-Muscle MyoHand `%MVC` · Rohmert Endurance · Interactive Mass-Discomfort Threshold Bar)**

[![License: MIT Code](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights: Research Only](https://img.shields.io/badge/Weights-Research%20%2F%20Non--Commercial-orange.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Pure--ONNX%20WebGPU%20%2F%20WASM-blue.svg)](https://huggingface.co/spaces/feedseawave/YOHO)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-feedseawave%2FYOHO-yellow.svg)](https://huggingface.co/feedseawave/YOHO)
[![Zero MediaPipe](https://img.shields.io/badge/Runtime-100%25%20Pure%20ONNX%20(Zero%20MediaPipe)-brightgreen.svg)](#architecture-100-pure-onnx--zero-mediapipe)
[![CPU Latency](https://img.shields.io/badge/Desktop%20CPU-~90--125%20ms%20End--to--End-success.svg)](#quick-start-pure-cpu--zero-pytorch--zero-mediapipe)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/feedseawave/YOHO/blob/main/colab_train_and_demo.ipynb)

**English** | [简体中文](README_ZH.md)

![YOHO v1.0 Public CC0 Showcase](assets/showcase_grid_v1_0.jpg)

---

## Overview

**YOHO (You Only Hold Once) v1.0** is a pure-vision (non-LLM), CPU- and browser-native musculoskeletal ergonomics engine designed for **Human Factors, UX Research, and Industrial Design** teams to evaluate handheld device grip comfort (smartphones, gamepads, mice, handheld tools) from a **single RGB photo** — supporting **single-hand (21 joints)** and **dual-hand (42 joints)** grasps with **100% self-trained ONNX models** and **zero MediaPipe / TFLite / PyTorch runtime dependencies**.

> **Try it instantly with zero installation:** Open the [YOHO v1.0 Live Browser Demo](https://huggingface.co/spaces/feedseawave/YOHO) — powered exclusively by `onnxruntime-web` (**WebGPU** with automatic **WASM SIMD** fallback), **real-time Live Webcam tracking**, a persistent top-right **Runtime Telemetry HUD** (`WebGPU/WASM · FPS · ms · 58.7 MB`), and our browser-native MyoHand 39-muscle QP solver. Every photo and camera frame stays **100% locally in your browser** (zero server uploads).

### What's New in YOHO v1.0?

1. **Complete Elimination of MediaPipe & TFLite at Runtime (100% Pure ONNX)**:
   - **Stage 1 (`yoho_det.onnx`, `4.58M` params / `17.50 MB`)**: Self-trained `MobileNetV3-Large + BiFPN/PANet` anchor-free QFL+GIoU detector (`384×384`, `~10 ms` desktop CPU) trained on **97,750** multi-scale images (COCO-WholeBody + COCO `cell phone/remote/mouse` + 32k open-world negatives + FreiHAND 3D-phone macro close-ups). Achieves **`98.5%`** validation negative refusal and cleanly rejects croissants, cups, laptops, books, and standalone desk phones.
   - **Stage 2 (`yoho_biomech.onnx`, `10.76M` params / `41.17 MB`)**: Self-trained `ConvNeXt-Pico + 4-stage 64×64 FPN + 512-bin SimCC` sub-pixel coordinate & biomechanics network (`256×256`), distilled offline on **136,740** samples/epoch (FreiHAND 3D MyoHand + 48,000 real wild COCO-WholeBody crops + 10,560 real open-world negatives). Replaces v0.4's coarse `14×14` DSNT head with sharp sub-pixel **21/42-joint skeletons (`0.0164` 2D MAE)**, 3D pose, 6-group `%MVC`, 0–10 comfort scores, and second-stage `hand_presence` verification (**`100%`** on FreiHAND test, **`99.5%`** on wild COCO val).
2. **True 23-DoF × 39-Muscle MyoHand Musculoskeletal Biomechanics (`src/biomechanics.py` & `web_demo/myohand_solver.js`)**:
   - Replaces v0.4's heuristic angular proxy with exact **23-DoF × 39-Muscle anatomical parameters** extracted from **MyoSuite / `myo_sim` (`myohand_r`, Apache 2.0)** derived from **OpenSim MoBL-ARMS** (Holzbaur et al., 2005; Saul et al., 2015) — peak isometric forces $F_{\max}$ (`N`), tendon length ranges, and finite-difference moment-arm matrices $R(q) = -\partial l/\partial q$.
   - Solves **Crowninshield & Brand (1981)** bounded quadratic minimum-fatigue muscle recruitment ($\min \sum a_i^2$, $a_i \in [0, 1]$) in **`~1.5 ms`** (NumPy) and **`< 0.3 ms`** (browser JS) with Hill force-length scaling, passive joint-capsule + FDP/EDC quadriga coupling, and Rohmert static endurance thresholds (`%MVC`).
   - **Mechanics-Native Output & Live Mass-Discomfort Threshold Bar (`60–650 g`)**: Instead of relying on an uncalibrated subjective `0–10` comfort headline, YOHO v1.0 leads directly with SI and physiological metrics — **Peak `%MVC`**, **6 anatomical muscle groups** (with `15% MVC` Rohmert reference line), **Tipping Torque (`N·m`)**, **Lever Arm (`mm`)**, **Anti-Slip Clamp (`N`)**, and **Rohmert Sustained Hold (`min`)**. When multiple biomechanical thresholds are exceeded simultaneously, YOHO flags **potential discomfort** and sweeps `60–650 g` live on a **Green / Amber / Red slider bar** to pinpoint the exact device weight (in grams) at which discomfort begins (dynamically updating at 60 FPS as you adjust **Hardware CoM Shift**). Optional lab subjective calibration (`0–10`) remains available via `src/calibrate.py`.

---

## Architecture (100% Pure ONNX · Zero MediaPipe)

```mermaid
flowchart LR
    A["Single RGB Photo"] --> B["Stage 1: yoho_det.onnx (4.58M MobileNetV3 + BiFPN, 384x384)"]
    B --> C{"Verified Hands?"}
    C -->|"0 Hands (or Standalone Device Only)"| R["Clean Hard Refusal (0 Skeletons)"]
    C -->|"1-2 Hand Crops (1.80x Context)"| D["Stage 2: yoho_biomech.onnx (10.76M ConvNeXt-Pico + 64x64 FPN + 512-Bin SimCC)"]
    D --> E{"Second-Stage hand_presence >= 0.48?"}
    E -->|"No"| R
    E -->|"Yes"| F["Sub-Pixel 21/42-Joint 2D + 3D Pose + Neural %MVC & Comfort"]
    B -->|"Device Box + User Mass (g) & CoM Shift"| G["Stage 3: Newtonian Torque & 23-DoF x 39-Muscle MyoHand QP Solver"]
    F --> G
    G --> H["Peak %MVC + 6-Group %MVC + N·m/mm/N + Mass Discomfort Bar + Strain X-Ray"]
```

---

## Benchmarks (YOHO v1.0)

Evaluated across **FreiHAND Unseen Test Split** (leakage-free contiguous 250-pose blocks), **COCO-WholeBody Wild Val (`4,200` real-world crops)**, **Stage-1 Open-World Detector Val (`4,392` images)**, and local zero-cherry-picking real-photo benchmarks.

> **Label Provenance:** All 0–10 comfort targets and `%MVC` labels are **deterministic musculoskeletal simulation outputs** computed from 3D hand kinematics, Newtonian rigid-body torque balance, and MyoHand/MoBL-ARMS anatomical tables (`src/biomechanics.py`) — **not human subjective ratings or EMG recordings**. Use `src/calibrate.py` with 30–100 lab participant ratings to calibrate to real user perception.

| Benchmark Split | Metric | YOHO v0.4 (Legacy Hybrid) | **YOHO v1.0 (Pure ONNX + MyoHand)** |
| :--- | :--- | :---: | :---: |
| **Runtime Dependencies** | MediaPipe / TFLite / PyTorch | MediaPipe + EfficientDet | **None (100% Pure ONNX)** |
| **Total Model Footprint** | Exported FP32 ONNX | 35.4 MB + 12.1 MB MP | **17.5 MB (`det`) + 41.2 MB (`biomech`)** |
| **Desktop CPU Speed** | End-to-End 1-Hand (`onnxruntime`) | ~45 ms (w/ MediaPipe) | **~90–125 ms (100% Pure ONNX)** |
| **FreiHAND Unseen Test** | **0–10 Overall MAE** | 0.676 | **`0.561`** |
| **FreiHAND Unseen Test** | **CoM Torque Balance MAE** | 0.590 | **`0.393`** |
| **FreiHAND Unseen Test** | **6-Group MyoHand `%MVC` MAE** | N/A | **`5.83%`** |
| **FreiHAND Unseen Test** | **2D Keypoint MAE (norm.)** | 0.0268 (`14×14` DSNT) | **`0.0164` (`512`-bin SimCC)** |
| **FreiHAND Unseen Test** | **Spearman ρ / Pearson r** | 0.833 / 0.841 | **`0.876` / `0.873`** |
| **FreiHAND Unseen Test** | **Hand Presence Accuracy** | 1.000 | **`1.000`** |
| **COCO-WholeBody Wild Val** | **Hand Presence Accuracy (`4,200` crops)** | N/A | **`0.995`** |
| **COCO-WholeBody Wild Val** | **512-Bin SimCC 2D MAE / `%MVC` MAE** | N/A | **`0.0389` / `9.57%`** |
| **Stage-1 Detector Val** | **Open-World Negative Refusal** | Relied on MediaPipe | **`0.985` (Self-Trained)** |
| **Stage-1 Detector Val** | **Device Recall / Hand Recall** | Relied on EfficientDet | **`0.763` / `0.728` (Self-Trained)** |
| **Real Wild CC0 Check (`28` photos)** | **Grasp Detection Rate** | — | **`27 / 28` (`96.4%`)** |
| **Hand-Free Negatives (`8` photos)** | **Clean Refusal (Croissant, Desk Phones, Cups, Laptops)** | — | **`8 / 8` (`100%`)** |

![YOHO v1.0 Training Curves](assets/training_curves_v1_0.png)

---

## Musculoskeletal Output Dimensions

1. **Newtonian Rigid-Body Mechanics**:
   - **Tipping Torque ($\tau$, `N·m`)**: gravitational overturning moment $\tau = m_{\text{eff}} g d_\perp$ (with bilateral counterbalance for dual-hand holds);
   - **CoM Lever Arm ($d_\perp$, `mm`)**: effective offset between device center-of-mass (including hardware CoM shift) and palm grip center;
   - **Anti-Slip Clamp Force ($F_{\text{grip}}$, `N`)**: minimum normal grip force required to prevent sliding & tipping ($\mu = 0.55$, safety factor $1.45$);
   - **Peak Muscle Recruitment (`%MVC`)**: peak static contraction across the 39 MyoHand muscles compared against Rohmert sustained-load thresholds (`~15% MVC`).
2. **6 Anatomical MyoHand Muscle Groups (`%MVC`)**:
   - *Thenar & Thumb Base* (`OP / APB / APL / EPB`)
   - *Thumb Pinch & Reach* (`FPL / EPL / FPB / ADP`)
   - *Index & Arch Intrinsics* (`1st–4th Dorsal/Palmar Interossei & Lumbricals`)
   - *Extrinsic Finger Flexors* (`FDS / FDP`)
   - *Wrist Stabilizers* (`ECR / ECU / FCR / FCU`)
   - *Pinky & Hypothenar Shelf* (`ADM / FDM / ODM / EDM`)
3. **Multi-Factor Discomfort Alert & Live Mass Tolerance Budget (`60–650 g`)**:
   - Flags **Potential Discomfort Risk** when `>= 2` objective physical criteria cross sustained-hold limits (`>15% MVC`, `>0.045 N·m` torque, `>5.0 N` clamp, or `>58%` joint ROM load) or any single indicator enters severe overload (`>28% MVC`, `>0.085 N·m`, `>9.5 N`);
   - Automatically sweeps `60–650 g` (`< 2 ms`) to paint the exact **Sustained Safe (Green) → Elevated Load (Amber) → Discomfort Onset (Red)** mass budget right onto the interactive slider bar.

---

## Quick Start (Pure CPU — Zero PyTorch & Zero MediaPipe)

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements-cpu.txt
python -m src.app
```

On first launch, `python -m src.app` automatically downloads `models/yoho_det.onnx` (`17.5 MB`) and `models/yoho_biomech.onnx` (`41.2 MB`) from [GitHub Releases (`v1.0.0`)](https://github.com/feedseawave/YOHO/releases/tag/v1.0.0) (with automatic fallback to [Hugging Face Hub](https://huggingface.co/feedseawave/YOHO), which also hosts PyTorch `.safetensors` weights `yoho_det.safetensors` & `yoho_biomech.safetensors` for direct PyTorch inference and fine-tuning) and opens `http://127.0.0.1:7860`, where you can:
1. Evaluate single-hand or dual-hand photos with live **Device Mass (`60–650 g`)** and **Hardware CoM Shift** sliders, 21/42-joint SimCC strain X-rays, Newtonian mechanics, and 6-group `%MVC` load bars;
2. Batch-evaluate folders of device prototypes/participants and export an Excel/SPSS/R-ready CSV including `tipping_torque_nm`, `lever_arm_mm`, `required_grip_force_n`, `peak_mvc_pct`, and all 6 muscle-group `%MVC` columns.

### Run the Pure-Browser Static Demo Locally

```bash
cd web_demo
python -m http.server 8000
# Open http://localhost:8000 (fetches yoho_det.onnx + yoho_biomech.onnx from HF Hub and caches them locally)
```

---

## Few-Shot Lab Subjective Calibration (Optional)

Align the MyoHand biomechanical baseline to your own lab participants' 0–10 subjective comfort ratings using 30–100 lab photos (`lab_ratings.csv` with columns `image_path,subjective_score`):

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

## Training from Scratch (FreiHAND + COCO-WholeBody Distillation)

Run the unified v1.0 multi-dataset preparation, offline 3D/MyoHand distillation, Stage-1 detector training, Stage-2 SimCC biomechanics training, evaluation, and ONNX export pipeline on a single GPU (T4 / L4 / A100 / H100):

```bash
git clone https://github.com/feedseawave/YOHO.git
cd YOHO
pip install -r requirements.txt
python scripts/h100_train_v1.py --data-root /content/data --output-dir /content/yoho_v1_out --stage all
```

Or click the **Open in Colab** badge at the top to launch the self-contained [colab_train_and_demo.ipynb](colab_train_and_demo.ipynb).

---

## Project Structure

```text
YOHO/
├── README.md                        # English documentation
├── README_ZH.md                     # Chinese documentation
├── LICENSE                          # MIT code license + Apache-2.0 MyoHand + Research weights notice
├── MODEL_CARD_HF.md                 # Hugging Face Model Card
├── requirements.txt                 # Full GPU training dependencies
├── requirements-cpu.txt             # Lightweight CPU inference dependencies (zero PyTorch / zero MediaPipe)
├── colab_train_and_demo.ipynb       # Self-contained Google Colab v1.0 notebook
├── web_demo/                        # 100% client-side pure-ONNX WASM + MyoHand JS static demo
│   ├── index.html
│   ├── style.css
│   ├── app.js                       # Pure onnxruntime-web 2-stage inference & 60 FPS slider re-solve
│   ├── myohand_solver.js            # 1-to-1 browser port of the 23-DoF x 39-Muscle MyoHand QP solver
│   ├── README.md                    # Hugging Face Static Space metadata
│   └── examples/                    # CC0 public-domain example images
├── assets/
│   ├── showcase_grid_v1_0.jpg       # 6-panel CC0 v1.0 pure-ONNX showcase
│   └── training_curves_v1_0.png     # 16-epoch v1.0 multi-task training & validation curves
├── scripts/
│   ├── h100_train_v1.py             # End-to-end v1.0 prep, offline distillation, Stage 1+2 training & ONNX export
│   ├── train_colab_v4.sh            # Legacy v0.4 training script
│   ├── train_colab_v3.sh            # Legacy v0.3 training script
│   └── build_colab_notebook.py      # Notebook bundler script
├── src/
│   ├── biomechanics.py              # 23-DoF x 39-Muscle MyoHand static equilibrium & Newtonian torque engine
│   ├── ergonomics.py                # Unified ergonomics API delegating to biomechanics.py
│   ├── inference_utils.py           # Pure NumPy/OpenCV geometry helpers (zero PyTorch / zero MediaPipe)
│   ├── detector.py                  # Stage-1 4.58M MobileNetV3-Large + BiFPN/PANet QFL+GIoU detector
│   ├── model.py                     # Stage-2 10.76M ConvNeXt-Pico + 64x64 FPN + 512-Bin SimCC network
│   ├── phone_aug.py                 # 3D-perspective bright/dark phone synthesis & open-world hard negatives
│   ├── dataset.py                   # Leakage-free FreiHAND + MyoHand cache loader
│   ├── train.py                     # Standalone Stage-2 training entrypoint
│   ├── export_onnx.py               # Single-file FP32 ONNX exporter (yoho_det.onnx & yoho_biomech.onnx)
│   ├── calibrate.py                 # Few-shot RidgeCV lab subjective calibrator
│   └── app.py                       # Gradio UI (pure-ONNX 2-stage + MyoHand live sliders + batch CSV)
└── tests/
    └── test_pipeline.py             # Unit tests for MyoHand 23x39 mechanics, geometry & notebook validity
```

---

## Known Physical Limitations

- **Quasi-Static Simulation vs. In-Vivo EMG / Subjective Ratings**: `%MVC` values are solved from a quasi-static minimum-fatigue optimization model using population-average OpenSim MoBL-ARMS / MyoHand parameters (right-hand geometry mirrored for left hands). They are physically grounded biomechanical estimates — not direct surface-EMG measurements or human psychophysical comfort ratings. Calibrate with `src/calibrate.py` when predicting subjective human scores.
- **2D Uniform-Mass Approximation (Adjustable via Sliders)**: By default, the device CoM is placed at the detected 2D bounding-box center with `200 g` nominal mass. Real phones with heavy top camera bumps or dense bottom batteries should be modeled using the **Device Mass (`g`)** and **Hardware CoM Shift (`%`)** controls.
- **Monocular Contact-Force Ambiguity & Heavy Backlit Silhouettes**: From a single front-view RGB image, fingers hovering a few millimeters behind a bezel look similar to lightly resting fingers, and pitch-black backlit silhouettes with no visible hand texture may be refused by the detector.
- **Closely Overlapping Hands**: When two hands heavily overlap in pixel space (e.g., tightly interlaced fingers), single-frame NMS may merge them into a single hand candidate.
- **Static Snapshot**: Evaluates instantaneous grasp kinematics and static torque balance; cumulative fatigue over extended duration depends on hold time and rest cycles.

---

## License & Citation

- **Source Code**: Released under the [MIT License](LICENSE).
- **YOHO Pretrained Weights** (`yoho_det.onnx`, `yoho_biomech.onnx`): Trained on **FreiHAND** (Zimmermann et al., *ICCV 2019*) and **COCO-WholeBody v1.0** (Jin et al., *ECCV 2020*); strictly for **research / non-commercial use only**.
- **Anatomical Tables & Backbones**: MyoHand 23-DoF × 39-Muscle tables from `myohub/myo_sim` (OpenSim MoBL-ARMS) and `timm` backbones are used under the **Apache 2.0 License** (see [LICENSE](LICENSE)).
- **Showcase Images**: All example photos in `assets/` and `web_demo/examples/` are sourced from **CC0 1.0 Public Domain** photography.

```bibtex
@misc{yoho2026,
  title  = {YOHO (You Only Hold Once) v1.0: Pure-ONNX Musculoskeletal Grasp Ergonomics Evaluator},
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
```
