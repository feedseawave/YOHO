---
license: other
license_name: freihand-non-commercial
license_link: https://lmb.informatik.uni-freiburg.de/projects/freihand/
pipeline_tag: keypoint-detection
library_name: onnx
tags:
  - computer-vision
  - keypoint-detection
  - hand-pose
  - human-factors
  - ergonomics
  - grasp-evaluation
  - dual-hand
  - onnx
  - cpu-inference
  - onnxruntime-web
datasets:
  - FreiHAND
---

# YOHO (You Only Hold Once) v0.4 — Handheld Grasp Ergonomics Evaluator

![YOHO v0.4 Hero Showcase](assets/yoho_hero_showcase.jpg)

**YOHO** predicts **0–10 handheld grasp ergonomic comfort scores**, **5 interpretable biomechanical dimensions** (including portrait top-heavy and landscape lateral-cantilever **Center-of-Mass tipping torque**), **21-joint discomfort strain**, and **`hand_presence` confidence** from a single RGB photo — running **100% locally on CPU (`~10.8 ms/hand` via `onnxruntime`) or directly in the browser (`onnxruntime-web` WASM)**.

- **Try It Live in Your Browser (100% Local WASM, Zero Upload):** [Hugging Face Space (`feedseawave/YOHO`)](https://huggingface.co/spaces/feedseawave/YOHO)
- **Source Code, Colab Notebook & Gradio App:** [GitHub (`feedseawave/YOHO`)](https://github.com/feedseawave/YOHO)

## Honest 3-Stage Runtime Architecture (Files Hosted Here)

Because a single 9M model trained solely on 32k bare-hand FreiHAND poses (with synthetic phones) cannot match million-scale pretrained open-world detectors on arbitrary wild backgrounds or pixel-level 2D finger localization, YOHO v0.4 ships an **out-of-the-box 3-stage hybrid pipeline** where each model stays within its proven strengths:

| File | Size | License | Role in Pipeline |
| :--- | :---: | :---: | :--- |
| `yoho_v0_4.onnx` | 35.37 MB | FreiHAND (Research / Non-Commercial) | **9.12M ConvNeXt-Pico Spatial FPN + DSNT**: 0–10 ergonomic comfort, 5 sub-scores, 21-joint strain, visual CoM, and device-gated heavy-occlusion verification |
| `hand_landmarker.task` | ~7.5 MB | Apache 2.0 (Google MediaPipe) | **Stage-1 Hand Localization** (`orig → 30% pad`): accurate 21/42-joint 2D skeleton overlay and sanity-gated 3D angles (Python ensemble mode) |
| `efficientdet_lite0.tflite` | 4.60 MB | Apache 2.0 (Google MediaPipe) | **Stage-2 Device Detection**: locates `cell phone` / `remote` boxes to approximate CoM via the 2D box center (uniform-mass assumption) and support dual-stage non-hand filtering |
| `yoho_v0_3.onnx` | 33.77 MB | FreiHAND (Research / Non-Commercial) | Archived legacy v0.3 checkpoint (8.71M) |

All three runtime files are mirrored directly in this Hugging Face repository for reliable, single-origin loading with automatic browser Cache API / local disk caching.

## Standalone `yoho_v0_4.onnx` Benchmarks

Trained on leakage-free 250-pose contiguous block splits of **FreiHAND** (20 base epochs @ 78,180 samples/epoch + 5 warm-start polish epochs @ 52,120 samples/epoch with sharp mask-extracted real-photo hard negatives). Evaluated on the **v0.4 wild-framing benchmark** (`±25°` tilt, `0.56–0.80×` scale, random shift, 55% 3D-perspective dark/bright-UI phone occlusion, and 10–12% hard negatives).

> **Label Provenance:** FreiHAND provides 3D hand keypoints only (no comfort ratings). All 0–10 targets are **deterministic, rule-based heuristic biomechanical proxy scores** computed from 3D joint angles and synthetic phone geometry (`src/ergonomics.py`), **not human subjective ratings**. The metrics below measure agreement with that proxy formula (and in-domain negative accuracy), not correlation with human participant ratings.

| Metric | Val (Best, Epoch 25) | Unseen Test Split |
| :--- | :---: | :---: |
| **Overall 0–10 MAE** | `0.674` | `0.676` |
| **Overall RMSE** | `0.879` | `0.884` |
| **CoM Torque Balance MAE (`com_balance`)** | `0.594` | `0.590` |
| **2D Keypoint MAE (normalized image coords)** | `0.0274` | `0.0268` |
| **Rank Correlation (Spearman ρ)** | `0.840` | `0.833` |
| **Linear Correlation (Pearson r)** | `0.844` | `0.841` |
| **Non-Hand Presence Accuracy (in-domain)** | `1.000` | `1.000` |

![YOHO v0.4 Training Curves](assets/training_curves_v0_4.png)

## Raw Model Outputs (`yoho_v0_4.onnx`)

Given a single `224×224` aspect-preserving (`BORDER_REPLICATE` letterbox) ImageNet-normalized RGB tensor (`image: [B, 3, 224, 224]`):
1. `scores [B, 6]` in `[0, 10]`: `[overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]`
2. `joint_strain [B, 21]` in `[0, 1]`: per-joint discomfort strain (standard 21-joint hand skeleton)
3. `joints_2d [B, 21, 2]` in `[0, 1]`: auxiliary normalized 2D image-plane joint coordinates (DSNT soft-argmax)
4. `hand_presence [B, 1]` in `[0, 1]`: hand-presence probability used inside the device-gated heavy-occlusion fallback (`>= 0.78`)

## Explicit Boundaries & Limitations
- Intended for **Human Factors / UX / Ergonomics research prototyping** and comparative handheld grasp screening.
- **Heuristic Proxy Labels**: Scores reflect a hand-crafted biomechanical formula over 3D joint angles and synthetic phone geometry (`src/ergonomics.py`), not human subjective ratings. Use `src/calibrate.py` (RidgeCV) with 30–100 lab participant ratings to align to real user perception.
- **2D Uniform-Mass CoM Approximation**: The runtime device CoM uses the detected 2D bounding-box center and assumes uniform mass distribution (ignoring internal weight asymmetry such as heavy camera modules).
- **2D Skeleton & Open-World Refusal**: When used completely standalone (without MediaPipe), `yoho_v0_4.onnx`'s `14×14` keypoint head is coarse on heavily tilted/cropped wild photos and its `hand_presence` head has limited exposure to out-of-distribution objects (e.g., food/pets). Always use the full 3-stage pipeline in `src/app.py` or `web_demo/` for real-world photos. On straight-on vertical holds, fingers hidden behind the phone are estimated by MediaPipe and may compress slightly toward the visible edge.
- **Monocular Contact Force & Mass**: Single-view 2D RGB cannot observe hidden fingertip contact force, actual device mass, or cumulative fatigue over extended use.
- **Heavy Occlusion**: When a phone is detected without visible hand landmarks (e.g., gloved or tightly cropped hand), the pipeline suppresses the 2D skeleton and clearly labels the output as a visual-only occluded estimate.
- **License**: `yoho_v0_4.onnx` / `yoho_v0_3.onnx` are strictly **Research / Non-Commercial Only** (FreiHAND, Zimmermann et al., *ICCV 2019*). `hand_landmarker.task` and `efficientdet_lite0.tflite` are redistributed under the **Apache 2.0 License** (Google LLC).
