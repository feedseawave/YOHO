---
license: other
license_name: research-non-commercial
license_link: https://lmb.informatik.uni-freiburg.de/projects/freihand/
pipeline_tag: keypoint-detection
library_name: onnx
tags:
  - computer-vision
  - keypoint-detection
  - hand-pose
  - biomechanics
  - musculoskeletal
  - ergonomics
  - human-factors
  - grasp-evaluation
  - dual-hand
  - simcc
  - onnx
  - safetensors
  - cpu-inference
  - onnxruntime-web
  - webgpu
datasets:
  - FreiHAND
  - COCO-WholeBody
---

# YOHO (You Only Hold Once) v1.0 — Pure-ONNX Musculoskeletal Grasp Ergonomics

![YOHO v1.0 CC0 Showcase](assets/showcase_grid_v1_0.jpg)

**YOHO v1.0** is a **100% MediaPipe-free, PyTorch-free pure-ONNX** handheld grasp ergonomics and musculoskeletal load evaluator. From a single RGB photo, two self-trained ONNX models + an exact **23-DoF × 39-Muscle MyoHand static-equilibrium solver** predict:

- **Sub-pixel 21- or 42-joint 2D skeletons** (`512`-bin SimCC over a `64×64` FPN) and 3D hand pose;
- **Newtonian rigid-body device mechanics & Rohmert endurance**: overturning tipping torque $\tau = m g d_\perp$ (`N·m`), CoM lever arm (`mm`), minimum anti-slip clamping force (`N`), and classical **Rohmert (1973)** isometric endurance (`min`), parameterized live by configurable **Device Mass (`60–650 g`)** and **Hardware CoM Shift**;
- **Musculoskeletal recruitment (`%MVC`)** across **6 clinically interpretable MyoHand muscle groups** (*Thenar & Thumb Base, Thumb Pinch & Reach, Index/FDI Intrinsics, Extrinsic Flexors, Pinky/Hypothenar Shelf, Wrist Torque Stabilizers*) via Crowninshield–Brand bounded quadratic optimization;
- **Multi-Factor Discomfort Warning & Live Mass Tolerance Bar (`60–650 g`)**: replaces arbitrary subjective comfort ratings with an objective multi-threshold discomfort indicator (`>15% MVC` Rohmert sustained limit, `>0.045 N·m` torque, `>5.0 N` clamp, or extreme joint ROM load) and sweeps `60–650 g` in real time to reveal the exact gram threshold where a grasp crosses from sustained-safe into fatigue & discomfort;
- **Strict Two-Stage Open-World Non-Hand & Standalone-Device Refusal** (`100%` refusal on croissants, cups, laptops, books, and standalone desk phones).

- **Try Live in Browser (100% Local Pure-ONNX WebGPU / WASM + Live Webcam, Zero Upload):** [Hugging Face Space (`feedseawave/YOHO`)](https://huggingface.co/spaces/feedseawave/YOHO)
- **Source Code, Training Scripts, Colab Notebook & Gradio App:** [GitHub (`feedseawave/YOHO`)](https://github.com/feedseawave/YOHO)

## Hosted v1.0.0 Weights (Pure ONNX + PyTorch Safetensors)

| File | Format | Size | Params | Role in YOHO v1.0 Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| `yoho_det.onnx` | ONNX (opset 18) | **17.50 MB** | **4.58M** | **Stage-1 Open-World Detector** (`MobileNetV3-Large + BiFPN/PANet`, `384×384`, QFL+GIoU): detects `hand` & `device` boxes (`~10 ms` desktop CPU) with `98.5%` open-world negative refusal |
| `yoho_biomech.onnx` | ONNX (opset 18) | **41.17 MB** | **10.76M** | **Stage-2 SimCC + Biomechanics Net** (`ConvNeXt-Pico + 64×64 FPN + 512-bin SimCC`, `256×256`): predicts 2D/3D hand joints, 6-group MyoHand `%MVC`, 21-joint strain, 0–10 comfort scores, `hand_presence`, and handedness |
| `yoho_det.safetensors` | Safetensors (`pt`) | **17.65 MB** | **4.58M** | PyTorch `state_dict` for `YOHODetectorNet` (`strict=True`, max diff vs ONNX `2.38e-7`; inference-folded BN absorbed into `conv.weight` + `bn.bias` — keep BN frozen in `eval()` if fine-tuning) |
| `yoho_biomech.safetensors` | Safetensors (`pt`) | **41.07 MB** | **10.76M** | Lossless, unfused PyTorch `state_dict` for `GraspErgonomicsNet` (`strict=True`, zero BatchNorm layers, max diff vs ONNX `4.0e-5`, ready for direct PyTorch inference or fine-tuning) |

*(Legacy v0.3/v0.4 checkpoints and all MediaPipe `.task` / `.tflite` binaries have been retired from this repository; v1.0.0 is 100% pure self-trained weights.)*

### Quick Load in PyTorch (`safetensors`)

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from src.detector import YOHODetectorNet
from src.model import GraspErgonomicsNet

det_path = hf_hub_download("feedseawave/YOHO", "yoho_det.safetensors")
bio_path = hf_hub_download("feedseawave/YOHO", "yoho_biomech.safetensors")

detector = YOHODetectorNet(pretrained=False).eval()
detector.load_state_dict(load_file(det_path), strict=True)

biomech = GraspErgonomicsNet(pretrained=False).eval()
biomech.load_state_dict(load_file(bio_path), strict=True)
```

## Benchmarks (YOHO v1.0)

Trained across **FreiHAND** (`32,560` 3D poses solved through the 23-DoF × 39-Muscle MyoHand equilibrium engine + 3D-perspective phone augmentation) and **COCO 2017 / COCO-WholeBody v1.0** (`97,750` multi-scale detector images + `48,000` real wild hand crops with `20,580` 3D-verified offline distilled labels, `3,149` real phone-in-hand CoM mechanics labels, and `10,560` real open-world hard-negative crops).

> **Label Provenance:** All 0–10 comfort scores and `%MVC` training targets are **deterministic biomechanical simulation outputs** computed from 3D hand kinematics, Newtonian torque balance, and OpenSim/MyoHand anatomical parameters (`src/biomechanics.py`), **not human subjective ratings or surface-EMG recordings**. Use `src/calibrate.py` (RidgeCV) with 30–100 lab participant ratings to calibrate to human subjective perception.

| Benchmark Split | Metric | YOHO v1.0 |
| :--- | :--- | :---: |
| **FreiHAND Unseen Test Split** | **0–10 Overall MAE** | **`0.561`** |
| **FreiHAND Unseen Test Split** | **CoM Torque Balance MAE** | **`0.393`** |
| **FreiHAND Unseen Test Split** | **6-Group MyoHand `%MVC` MAE** | **`5.83%`** |
| **FreiHAND Unseen Test Split** | **512-Bin SimCC 2D MAE (norm.)** | **`0.0164`** |
| **FreiHAND Unseen Test Split** | **Spearman ρ / Pearson r** | **`0.876` / `0.873`** |
| **FreiHAND Unseen Test Split** | **Hand Presence Accuracy** | **`1.000`** |
| **COCO-WholeBody Wild Val (`4,200` crops)** | **Hand Presence Accuracy** | **`0.995`** |
| **COCO-WholeBody Wild Val (`4,200` crops)** | **512-Bin SimCC 2D MAE (norm.)** | **`0.0389`** |
| **COCO-WholeBody Wild Val (`4,200` crops)** | **6-Group MyoHand `%MVC` MAE** | **`9.57%`** |
| **Stage-1 Detector Val (`4,392` images)** | **Open-World Negative Refusal** | **`0.985`** |
| **Stage-1 Detector Val (`4,392` images)** | **Device Recall / Hand Recall** | **`0.763` / `0.728`** |
| **Wild CC0 Real-Photo Sanity Check (`28` photos)** | **Grasp Detection Rate** | **`27 / 28` (`96.4%`)** |
| **Hand-Free Negative Sanity Check (`8` photos)** | **Clean Refusal (Croissant, Desk Phones, Cups, Laptops)** | **`8 / 8` (`100%`)** |

![YOHO v1.0 Training Curves](assets/training_curves_v1_0.png)

## Raw ONNX Input / Output Contract

1. **`yoho_det.onnx`**
   - Input: `image [B, 3, 384, 384]` (ImageNet-normalized RGB, `114`-padded letterbox)
   - Output: `detections [B, 3024, 6]` = `[x1, y1, x2, y2, hand_score, device_score]` in normalized `[0, 1]` letterbox coords.
2. **`yoho_biomech.onnx`**
   - Input: `image [B, 3, 256, 256]` (ImageNet-normalized RGB, `1.80×` square `BORDER_REPLICATE` hand context crop)
   - Outputs:
     - `scores [B, 6]` in `[0, 10]`: `[overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]`
     - `muscle_mvc [B, 6]` in `[0, 100]`: 6 MyoHand muscle group `%MVC` predictions
     - `joint_strain [B, 21]` in `[0, 1]`: per-joint discomfort load
     - `joints_2d [B, 21, 2]` in `[0, 1]`: sub-pixel `512`-bin SimCC 2D coordinates
     - `joints_3d [B, 21, 3]`: wrist-centered palm-normalized 3D skeleton
     - `hand_meta [B, 2]` in `[0, 1]`: `[hand_presence, is_right_hand]`

## Explicit Boundaries & License
- **Simulation vs. Human EMG / Psychophysics**: Musculoskeletal `%MVC` is solved via quasi-static minimum-fatigue optimization (Crowninshield & Brand 1981) using population-average OpenSim MoBL-ARMS / MyoHand right-hand parameters (mirrored for left hands). It does not measure individual muscle cross-sectional area, tendon pathology, or dynamic co-contraction EMG.
- **Monocular Contact-Force Ambiguity & Heavy Silhouettes**: Single-view 2D RGB cannot observe hidden contact force behind a device bezel or track pitch-black backlit silhouettes with no visible hand texture.
- **Weights License**: Strictly **Research / Non-Commercial Only** due to training on FreiHAND and COCO-WholeBody. Source code is MIT; MyoHand anatomical tables & `timm` backbones are Apache 2.0.
