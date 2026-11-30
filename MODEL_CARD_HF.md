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

# YOHO (You Only Hold Once) v0.3 — Single-Image Grasp Ergonomics Evaluator

**YOHO** predicts **0–10 hand grasp ergonomic comfort scores**, **5 interpretable biomechanical dimensions** (including portrait top-heavy and landscape cantilever **Center-of-Mass tipping torque**), **21-joint discomfort strain**, and **through-occlusion 21-joint 2D hand anatomy** from a single RGB photo.

- **Architecture:** `convnext_pico.d1_in1k` + shared-bottleneck multi-task heads (**8.71M parameters**)
- **Deployment:** Single self-contained FP32 ONNX (**33.77 MB**), **10.68 ms/image (~94 FPS) on standard CPU** (zero PyTorch required via `onnxruntime`)
- **Validation Performance (v0.3, 20 epochs, unseen pose blocks w/ 50% portrait & landscape phone occlusion):**
  - **Best Val 0–10 Overall MAE:** `0.579` (Epoch 20: `0.582`)
  - **CoM Torque Balance MAE:** `0.551`
  - **Spearman ρ / Pearson r:** `0.858` / `0.860`
- **Code, Colab Notebook & Gradio App:** [https://github.com/feedseawave/YOHO](https://github.com/feedseawave/YOHO)

## Model Outputs
Given a single 224×224 aspect-preserving RGB image (`image: [B, 3, 224, 224]`):
1. `scores [B, 6]` in `[0, 10]`: `[overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]`
2. `joint_strain [B, 21]` in `[0, 1]`: per-joint discomfort strain (standard 21-joint hand skeleton)
3. `joints_2d [B, 21, 2]` in `[0, 1]`: normalized 2D image-plane joint coordinates (robust to dark-screen occlusion)

## Limitations & Intended Use
- Intended for **Human Factors / UX / Ergonomics research prototyping** and comparative handheld grasp screening.
- Single-view 2D RGB cannot observe hidden contact force (e.g., hovering fingertips behind a bezel), actual device weight, or cumulative long-duration fatigue.
- **Research / Non-Commercial Only**: Weights trained on FreiHAND inherit FreiHAND's non-commercial academic license. Cite Zimmermann et al., *ICCV 2019* if used in research.
