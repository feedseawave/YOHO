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
short_description: Pure-ONNX 39-muscle MyoHand %MVC & mass-discomfort bar WASM
---

# YOHO (You Only Hold Once) v1.0 — Pure-ONNX Live Browser Demo

Interactive, **100% client-side, zero-MediaPipe** handheld grasp ergonomics & musculoskeletal load evaluator powered exclusively by **`onnxruntime-web` (WebAssembly)** and our **23-DoF × 39-Muscle MyoHand static-equilibrium solver**:

1. **Stage 1 — Pure-ONNX Hand & Device Detector (`yoho_det.onnx`, 4.58M / 17.5 MB)** — multi-scale anchor-free `MobileNetV3-Large + BiFPN/PANet` detecting single/dual hands (`hand`) and handheld devices (`device`), cleanly refusing non-hand scenes and standalone desk phones.
2. **Stage 2 — Pure-ONNX 512-Bin SimCC + Biomechanics (`yoho_biomech.onnx`, 10.76M / 41.2 MB)** — `ConvNeXt-Pico + 64×64 FPN + 512-bin SimCC` predicting sub-pixel 21/42-joint 2D skeletons, 3D pose, 6-group muscle `%MVC`, 0–10 comfort scores, and second-stage `hand_presence` verification.
3. **Stage 3 — Live 60 FPS Newtonian Mechanics, Rohmert Endurance & Mass Discomfort Threshold Bar (`myohand_solver.js`, `< 2 ms` sweep)** — outputs pure physical quantities (**Peak `%MVC`**, **6 anatomical muscle groups** against Rohmert's `15% MVC` sustained limit, **Tipping Torque `N·m`**, **Lever Arm `mm`**, **Anti-Slip Clamp `N`**, and **Rohmert sustained hold `min`**), flags **potential discomfort** objectively when multiple thresholds are exceeded, and paints an interactive **Green / Amber / Red mass-tolerance bar (`60–650 g`)** showing the exact gram weight where discomfort begins as you drag **Device Mass** or **Hardware CoM Shift**.

- **Zero MediaPipe / Zero Server Uploads**: Photos never leave your browser tab; both ONNX models are fetched from `feedseawave/YOHO` and cached via the browser Cache API.
- **Model & Source Code**: [Hugging Face `feedseawave/YOHO`](https://huggingface.co/feedseawave/YOHO) · [GitHub `feedseawave/YOHO`](https://github.com/feedseawave/YOHO)
