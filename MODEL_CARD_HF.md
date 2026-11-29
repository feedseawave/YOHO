---
license: other
license_name: freihand-non-commercial
license_link: https://lmb.informatik.uni-freiburg.de/projects/freihand/
tags:
  - computer-vision
  - human-factors
  - ergonomics
  - hand-pose
  - grasp-evaluation
  - onnx
  - cpu-inference
datasets:
  - FreiHAND
library_name: onnx
---

# YOHO (You Only Hold Once) — Single-Image Grasp Ergonomics Evaluator

**YOHO** predicts **0–10 hand grasp ergonomic comfort scores**, **5 interpretable biomechanical dimensions** (including handheld **Center-of-Mass tipping torque**), **21-joint discomfort strain**, and **through-occlusion 21-joint 2D hand anatomy** from a single RGB photo.

- **Architecture:** `convnext_pico.d1_in1k` + shared-bottleneck multi-task heads (**8.71M parameters**)
- **Deployment:** Single self-contained FP32 ONNX (~33.8 MB), **~15–21 ms/image on standard CPU** (zero PyTorch required)
- **Code & Gradio App:** [https://github.com/feedseawave/YOHO](https://github.com/feedseawave/YOHO)

## Model Outputs
Given a single 224×224 aspect-preserving RGB image (`image: [B, 3, 224, 224]`):
1. `scores [B, 6]` in `[0, 10]`: `[overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]`
2. `joint_strain [B, 21]` in `[0, 1]`: per-joint discomfort strain (standard 21-joint hand skeleton)
3. `joints_2d [B, 21, 2]` in `[0, 1]`: normalized 2D image-plane joint coordinates (robust to dark-screen occlusion)

## Limitations & Intended Use
- Intended for **Human Factors / UX / Ergonomics research prototyping** and comparative grasp screening.
- Single-view 2D RGB cannot observe hidden contact force (e.g., hovering fingertips behind a bezel), actual device weight, or cumulative long-duration fatigue.
- **Research / Non-Commercial Only**: Weights trained on FreiHAND inherit FreiHAND's non-commercial academic license. Cite Zimmermann et al., *ICCV 2019* if used in research.
