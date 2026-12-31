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
  - DexYCB
---

# YOHO (You Only Hold Once) v2.0 — Pure-ONNX Musculoskeletal Grasp Ergonomics

![YOHO v2.0 Multi-Source Training & Validation Curves](assets/training_curves_v2_0.png)

**YOHO v2.0** is a **100% self-contained pure-ONNX** handheld grasp ergonomics and musculoskeletal load evaluator (zero PyTorch required at inference). From a single RGB photo, two self-trained ONNX models + an **Exact-BPP 23-DoF × 39-Muscle MyoHand static-equilibrium solver** predict:

- **Sub-pixel 21- or 42-joint 2D skeletons** (`512`-bin SimCC over a `64×64` FPN) and **2D-aligned refined 3D hand pose** (`7.85 mm` PA-MPJPE on leakage-free 8-camera FreiHAND test; `7.22 mm` on occluded DexYCB-MV S0 test);
- **v2.0 5-Finger Object Contact (`finger_contact [5]`) & 3D Gravity Viewing Pitch (`gravity_pitch [2]`)**: modulates MyoHand clamping force distribution across contacting fingers (with exact Newtonian force conservation) and initializes 3D viewing pitch automatically;
- **Newtonian 3D-pitch rigid-body mechanics & 3CC-r dynamic fatigue**: overturning tipping torque $\tau = m g d_\perp$ (`N·m`), CoM lever arm (`mm`), minimum anti-slip/anti-drop clamping force (`N`) across **3D viewing tilt (`-75°` lying overhead to `+90°` upright)**, classical **Rohmert (1973)** isometric endurance (`min`), and **Three-Compartment Controller (3CC-r)** dynamic fatigue & `30×` hyperemic rest recovery (Xia & Frey-Law, 2008; Frey-Law et al., 2012; Looft et al., 2018);
- **Exact-BPP Musculoskeletal Recruitment (`%MVC`)** across **6 clinically interpretable MyoHand muscle groups** (*Thenar & Thumb Base, Thumb Pinch & Reach, Index/FDI Intrinsics, Extrinsic Flexors, Pinky/Hypothenar Shelf, Wrist Torque Stabilizers*) solved via Exact Active-Set Block Principal Pivoting (`KKT ~ 1e-16`, `0.000%` Python ↔ Browser JS parity);
- **Strict Two-Stage Open-World Non-Hand & Standalone-Device Refusal** (`98.5%` detector val negative refusal; `100%` refusal on end-to-end COCO negative benchmark).

- **Try Live in Browser (100% Local Pure-ONNX WebGPU / WASM + Live Webcam, Zero Upload):** [Hugging Face Space (`feedseawave/YOHO`)](https://huggingface.co/spaces/feedseawave/YOHO)
- **Source Code, Training Scripts, Colab Notebook & Gradio App:** [GitHub (`feedseawave/YOHO`)](https://github.com/feedseawave/YOHO)

## Hosted v2.0.0 Weights (Pure ONNX + PyTorch Safetensors)

| File | Format | Size | Params | SHA-256 (Prefix) | Role in YOHO v2.0 Pipeline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `yoho_det.onnx` | ONNX (opset 18) | **17.51 MB** | **4.58M** | `2e63fc82e71d...` | **Stage-1 Class-Decoupled Detector** (`MobileNetV3-Large + BiFPN/PANet`, `384×384`, 10-col `[hand(5), device(5)]`, QFL+GIoU): `dev AP50 = 0.809`, `neg refusal = 98.5%` (`15.9 ms` CPU) |
| `yoho_biomech.onnx` | ONNX (opset 18) | **41.44 MB** | **10.83M** | `2aff7a584fb1...` | **Stage-2 v2.0 SimCC + 3D + Contact + Pitch Net** (`ConvNeXt-Pico + 64×64 FPN + 512-bin SimCC`, `256×256`): 8 outputs (`scores, muscle_mvc, joint_strain, joints_2d, joints_3d, hand_meta, finger_contact, gravity_pitch`) |
| `yoho_det.safetensors` | Safetensors (`pt`) | **17.65 MB** | **4.58M** | `f470ed0659fa...` | Unfused PyTorch `state_dict` for `YOHODetectorNet(class_decoupled=True)` (`strict=True`, max diff vs ONNX `2.38e-7`, `bn_folded=false`, ready for fine-tuning) |
| `yoho_biomech.safetensors` | Safetensors (`pt`) | **41.34 MB** | **10.83M** | `4615d114394d...` | Unfused PyTorch `state_dict` for `GraspErgonomicsNet(enable_v2_heads=True)` (`strict=True`, max diff vs ONNX `9.63e-5`, ready for direct PyTorch inference or fine-tuning) |

Full verified SHA-256 digests are pinned in `src/app.py` (`EXPECTED_WEIGHT_SHA256`) and `assets/metrics_v2.json`. All ONNX and Safetensors binaries are verified to contain **0 local filesystem path or stack-trace leaks**.

### Quick Load in PyTorch (`safetensors`)

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from src.detector import YOHODetectorNet
from src.model import GraspErgonomicsNet

det_path = hf_hub_download("feedseawave/YOHO", "yoho_det.safetensors")
bio_path = hf_hub_download("feedseawave/YOHO", "yoho_biomech.safetensors")

detector = YOHODetectorNet(pretrained=False, class_decoupled=True).eval()
detector.load_state_dict(load_file(det_path), strict=True)

biomech = GraspErgonomicsNet(pretrained=False, enable_v2_heads=True).eval()
biomech.load_state_dict(load_file(bio_path), strict=True)
```

## Leakage-Free Multi-Suite Benchmarks (YOHO v2.0)

Trained across **FreiHAND** (strictly contiguous **8-camera-aligned** split with zero cross-view leakage, `32,560` Exact-BPP MyoHand poses), **COCO 2017 / COCO-WholeBody v1.0** (`is_val=True` clean human-GT validation with zero teacher overwrite), and **DexYCB-MV** (`pyxploiter/HandMvNet-DexYCB-MV`, `CC BY-NC 4.0`, `30,000` train / `2,402` val / `4,000` test real occluded multi-view RGB-D grasps — streamed in pure MIT code with zero GPLv3 toolkit code and zero MANO `.pkl`).

> **Label Provenance:** All 0–10 comfort scores and `%MVC` training targets are **deterministic Exact-BPP MyoHand musculoskeletal simulation outputs** computed from 3D hand kinematics and Newtonian torque balance (`src/biomechanics.py`), **not human subjective ratings or surface-EMG recordings**. Use `src/calibrate.py` (`GroupKFold` RidgeCV) with 30–100 lab participant ratings to calibrate to human subjective perception.

| Benchmark Split (Zero Leakage) | Metric | YOHO v2.0 | Notes |
| :--- | :--- | :---: | :--- |
| **Stage-1 Detector Val (`5,592` imgs)** | **Hand F1 / Prec / AP50** | **`0.750` / `88.4%` / `0.643`** | Exact deployment NMS + `max_hands=2` + 1-to-1 `IoU>=0.50` + pos-FP penalty |
| **Stage-1 Detector Val (`5,592` imgs)** | **Device F1 / Prec / AP50** | **`0.844` / `87.2%` / `0.809`** | Class-decoupled 10-col `[hand(5), device(5)]` |
| **Stage-1 Detector Val (`5,592` imgs)** | **Open-World Negative Refusal** | **`98.5%`** | COCO non-hand & standalone device scenes |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **3D `PA-MPJPE` / 2D SimCC MAE** | **`7.85 mm` / `0.0176`** | Strictly contiguous 8-camera block split (0 cross-view leaks) |
| **FreiHAND Unseen Test (8-Cam Aligned)** | **Overall MAE (`ρ` / `r`) / `%MVC` MAE** | **`0.593` (`0.896`/`0.896`) / `8.44%`** | Exact-BPP MyoHand QP targets (`Presence = 99.97%`) |
| **COCO-WholeBody Wild Val Clean** | **2D SimCC MAE / Presence Acc** | **`0.0395` / `99.19%`** | Pure human GT (`is_val=True`, zero teacher overwrite) |
| **COCO-WholeBody Wild Val Clean** | **3D `PA-MPJPE` / `%MVC` MAE** | **`8.27 mm` / `12.75%`** | Evaluated on teacher-verified subset (`ergo_eval_coverage = 37.8%`) |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **Occluded 3D `PA-MPJPE` / 2D MAE** | **`7.22 mm` / `0.0242`** | Standard DexYCB S0 unseen-sequence split (`Presence = 99.98%`) |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **5-Finger Contact F1 (`P` / `R`)** | **`92.5%` (`91.7%` / `93.3%`)** | Grasp object mask + 3D proximity contact supervision |
| **DexYCB-MV S0 Held-Out Sequences (`4,000`)** | **3D Gravity Viewing Pitch MAE** | **`0.98°`** | Evaluated on calibrated tabletop camera elevations `[29.4°–90.0°]` |
| **True End-to-End Full-Image (`500`+`100`)** | **Hand Det / Neg Refusal / 2D EPE** | **`100.0%` / `100.0%` / `0.106` (`4.57 px`)** | Stage-1 ONNX → Stage-2 ONNX (zero Oracle GT crop boxes) |

### Public Forearm HD-sEMG Solver Benchmark (PhysioNet Hyser v2.0.0, Zero-Shot & Leakage-Free)

Evaluated zero-shot (zero parameters fitted to sEMG; no new human data collected; independent `mvc_dataset` calibration with zero test-sequence quantiles; fixture-faithful 15-DoF flexion/extension equilibrium) on `10` public recordings (`subject01`–`subject10`, `4,860` frames, `random_sample1`, fixed physiological `100 ms` EMD) from [PhysioNet Hyser v2.0.0](https://doi.org/10.13026/hxan-pe94) (`ODC-By v1.0`, Jiang et al., *IEEE TNSRE* 2021):
- **Extrinsic Flexors vs. Volar 128-ch `FD+FP`**: **Median Spearman $\rho = 0.630$** (`mean 0.633 ± 0.121`, Pearson median `0.667`, raw `0 ms` `0.555`), beating naive force sum (`0.602`) on **`7/10`** subjects.
- **Extrinsic Extensors vs. Dorsal 128-ch `ED+EP`**: **Median Spearman $\rho = 0.570$** (`mean 0.499 ± 0.213`, Pearson median `0.608`, raw `0 ms` `0.508`), beating naive force sum (`0.563`) on **`8/10`** subjects.
- **Total Forearm Effort, Balance & Selectivity**: total forearm **Median $\rho = 0.658$**, flexor–extensor balance **Median $\rho = 0.747$** (causal `||F|| >= 5.0 N` gate), **`10/10`** volar flexor selective and **`8/10`** strict bidirectional selective (`S05, S08` flexion-dominated). *(Validates the MyoHand force-to-muscle QP solver on public isometric finger-force recordings; does not replace in-vivo validation of monocular RGB contact-force estimation.)*

![Public PhysioNet Hyser HD-sEMG Zero-Shot Benchmark](assets/semg_validation_hyser.png)

## Raw ONNX Input / Output Contract (v2.0)

1. **`yoho_det.onnx`**
   - Input: `image [B, 3, 384, 384]` (ImageNet-normalized RGB, `114`-padded letterbox)
   - Output: `detections [B, 3024, 10]` = `[hx1, hy1, hx2, hy2, hand_score, dx1, dy1, dx2, dy2, device_score]` in normalized `[0, 1]` letterbox coords (decoders auto-support both v1.0 6-col and v2.0 10-col tensors).
2. **`yoho_biomech.onnx`**
   - Input: `image [B, 3, 256, 256]` (ImageNet-normalized RGB, `1.80×` square `BORDER_REPLICATE` hand context crop)
   - Outputs:
     - `scores [B, 6]` in `[0, 10]`: `[overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]`
     - `muscle_mvc [B, 6]` in `[0, 100]`: 6 MyoHand muscle group `%MVC` predictions
     - `joint_strain [B, 21]` in `[0, 1]`: per-joint discomfort load
     - `joints_2d [B, 21, 2]` in `[0, 1]`: sub-pixel `512`-bin SimCC 2D coordinates
     - `joints_3d [B, 21, 3]`: wrist-centered palm-normalized 2D-aligned refined 3D skeleton
     - `hand_meta [B, 2]` in `[0, 1]`: `[hand_presence, is_right_hand]`
     - `finger_contact [B, 5]` in `[0, 1]`: `[thumb, index, middle, ring, pinky]` object contact probabilities
     - `gravity_pitch [B, 2]`: unit `[sin(theta), cos(theta)]` viewing pitch estimate

## Explicit Boundaries & License
- **Simulation vs. Human EMG / Psychophysics**: Musculoskeletal `%MVC` is solved via quasi-static minimum-fatigue optimization (Crowninshield & Brand 1981) using population-average OpenSim MoBL-ARMS / MyoHand right-hand parameters (mirrored for left hands).
- **DexYCB S0 Split & Gravity Pitch Scope**: DexYCB metrics reflect the standard **S0 unseen-sequence split** across calibrated tabletop camera elevations `[29.4°–90.0°]`; unconstrained in-the-wild camera pitch (e.g., supine overhead) should still be verified or adjusted with the live pitch slider.
- **Weights License**: Strictly **Research / Non-Commercial Only** due to training on FreiHAND, COCO-WholeBody, and DexYCB (`CC BY-NC 4.0`). Source code is MIT; MyoHand anatomical tables & `timm` backbones are Apache 2.0.
