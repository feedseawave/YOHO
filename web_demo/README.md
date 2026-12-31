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
short_description: Pure-ONNX v2.0 WebGPU/WASM MyoHand %MVC, Contact & 3D Pitch
---

# YOHO (You Only Hold Once) v2.0 — Pure-ONNX WebGPU / WASM Live Browser Demo

Interactive, **100% client-side, pure-ONNX** handheld grasp ergonomics & musculoskeletal load evaluator powered exclusively by **`onnxruntime-web` (WebGPU with automatic WASM SIMD fallback)** and our **Exact-BPP 23-DoF × 39-Muscle MyoHand static-equilibrium solver** — supporting both **drag-and-drop / paste photos** and **real-time Live Webcam streaming**:

1. **Stage 1 — Class-Decoupled Pure-ONNX Hand & Device Detector (`yoho_det.onnx`, 4.58M / 17.5 MB, 10-col)** — multi-scale anchor-free `MobileNetV3-Large + BiFPN/PANet` with class-decoupled `[hand(5), device(5)]` regression detecting single/dual hands and concentric handheld devices (`dev AP50 = 0.809`, `neg refusal = 98.5%`).
2. **Stage 2 — Pure-ONNX 512-Bin SimCC + 3D Pose + 5-Finger Contact + 3D Pitch (`yoho_biomech.onnx`, 10.83M / 41.4 MB)** — `ConvNeXt-Pico + 64×64 FPN + 512-bin SimCC` with 2D-aligned residual 3D refinement (`7.85 mm` FreiHAND 8-cam PA-MPJPE; `7.22 mm` DexYCB S0 occluded PA-MPJPE), predicting 21/42-joint 2D/3D skeletons, 5-finger object contact (`92.5%` F1), 3D gravity viewing pitch, 6-group `%MVC`, and open-world `hand_presence`.
3. **Stage 3 — Exact-BPP 60 FPS 3D-Pitch Newtonian Mechanics, 3CC-r Dynamic Fatigue & Mass Discomfort Bar (`myohand_solver.js`, `KKT ~ 1e-16`, `0.000%` Python ↔ JS parity)** — couples v2.0 5-finger contact weights and auto-estimated 3D viewing pitch with live **Device Mass (`60–650 g`)**, **Hardware CoM Shift**, and **Viewing Pitch (`-75°..+90°`)** sliders, outputting **Peak `%MVC`**, **6 anatomical muscle groups** against Rohmert's `15% MVC` sustained limit, **Tipping Torque (`N·m`)**, **Lever Arm (`mm`)**, **Anti-Slip Clamp (`N`)**, **3CC-r Dynamic Fatigue & `30×` Rest Recovery**, and a live **Green / Amber / Red mass-tolerance bar**.

- **WebGPU + Automatic WASM SIMD Fallback & Live Telemetry HUD**: Automatically probes `navigator.gpu.requestAdapter()`, runs a 1-shot numerical warmup, and falls back cleanly to WASM SIMD if WebGPU is unavailable. The persistent top-right Telemetry HUD displays live backend status (clickable `WebGPU ↔ WASM` toggle), rolling `FPS`, per-frame latency (`ms`), and total cached ONNX footprint (`59.0 MB`).
- **Real-Time Live Webcam & Zero Server Uploads**: Photos and camera frames never leave your browser tab; both ONNX models are fetched from `feedseawave/YOHO` and cached via the browser Cache API.
- **Model & Source Code**: [Hugging Face `feedseawave/YOHO`](https://huggingface.co/feedseawave/YOHO) · [GitHub `feedseawave/YOHO`](https://github.com/feedseawave/YOHO)
