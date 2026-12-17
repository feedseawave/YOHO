---
title: YOHO — Handheld Grasp Ergonomics
emoji: ✋
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
license: mit
models:
  - feedseawave/YOHO
short_description: 0-10 handheld grasp comfort, CoM lever arm & 21/42-joint strain in WASM
---

# YOHO (You Only Hold Once) v0.4 — Live Browser Demo

Interactive, 100% client-side, zero-config handheld grasp ergonomics evaluator powered by an honest **3-stage hybrid WebAssembly pipeline**:

1. **Hand Localization (MediaPipe `HandLandmarker`, Apache 2.0)** — automatic original → 30% padded detection for accurate 21- or 42-joint 2D landmarks on close-ups, wide shots, and two-hand holds.
2. **Device Detection & Physical CoM (MediaPipe `EfficientDet-Lite0`, Apache 2.0)** — detects `cell phone` / `remote` bounding boxes to ground the Center-of-Mass (CoM) torque lever arm in real image geometry and enforce strict non-hand refusal.
3. **Ergonomic Comfort & Occlusion Scorer (`yoho_v0_4.onnx`, 9.12M ConvNeXt-Pico FPN + DSNT)** — runs via `onnxruntime-web` (WASM) to score 0–10 overall comfort, 5 biomechanical dimensions, 21-joint strain load, and device-gated heavy-occlusion estimates.

- **Zero Server Uploads**: All inference runs locally inside your browser tab; all 3 model files are fetched from `feedseawave/YOHO` and cached in the browser Cache API.
- **Model & Source Code**: [Hugging Face `feedseawave/YOHO`](https://huggingface.co/feedseawave/YOHO) · [GitHub `feedseawave/YOHO`](https://github.com/feedseawave/YOHO)
