"""Build a single self-contained pure-English Google Colab notebook for YOHO v1.0.

When run on Google Colab, this notebook writes all v1.0 `src/` and `scripts/` modules
into `/content/YOHO`, downloads FreiHAND + COCO 2017 + COCO-WholeBody v1.0, computes
23-DoF x 39-Muscle MyoHand static-equilibrium labels and offline 3D distillation crops,
trains both Stage-1 (`yoho_det.onnx`, 4.58M) and Stage-2 (`yoho_biomech.onnx`, 10.76M
ConvNeXt-Pico + 64x64 FPN + 512-bin SimCC) models, exports single-file FP32 ONNX weights
with zero MediaPipe runtime dependencies, and optionally launches the Gradio UI.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBED_FILES = [
    "src/__init__.py",
    "src/biomechanics.py",
    "src/ergonomics.py",
    "src/inference_utils.py",
    "src/detector.py",
    "src/phone_aug.py",
    "src/dataset.py",
    "src/model.py",
    "src/train.py",
    "src/export_onnx.py",
    "src/calibrate.py",
    "src/app.py",
    "scripts/h100_train_v1.py",
]


def _md_cell(text: str) -> dict:
    lines = text.splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def _code_cell(code: str) -> dict:
    lines = code.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_notebook() -> Path:
    cells = [
        _md_cell(
            """# YOHO (You Only Hold Once) v1.0 — Pure-ONNX Musculoskeletal Grasp Ergonomics

- **100% MediaPipe-Free Pure-ONNX Runtime**: Trains two self-contained ONNX models — **Stage-1 `yoho_det.onnx`** (`4.58M` MobileNetV3-Large + BiFPN/PANet QFL+GIoU hand & device detector) and **Stage-2 `yoho_biomech.onnx`** (`10.76M` ConvNeXt-Pico + `64x64` FPN + `512`-bin SimCC sub-pixel 2D/3D pose & musculoskeletal load network).
- **23-DoF x 39-Muscle MyoHand Biomechanics**: Uses exact anatomical force & moment-arm tables from `MyoSuite / myo_sim` (OpenSim MoBL-ARMS, Apache 2.0) to solve Crowninshield-Brand minimum-fatigue `%MVC` muscle recruitment and Newtonian tipping torque (`N*m`).
- **Self-Contained Workflow**: Running the cells below writes all v1.0 modules into `/content/YOHO`, prepares FreiHAND + COCO-WholeBody, runs offline distillation and two-stage training, exports both FP32 ONNX models, and optionally launches the Gradio UI."""
        ),
        _code_cell(
            """# 1. Check GPU environment and initialize working directory
!nvidia-smi

import os
from pathlib import Path

WORK_DIR = Path('/content/YOHO')
(WORK_DIR / 'src').mkdir(parents=True, exist_ok=True)
(WORK_DIR / 'scripts').mkdir(parents=True, exist_ok=True)
os.chdir(WORK_DIR)
print('Work dir:', os.getcwd())"""
        ),
        _code_cell(
            """# 2. Install dependencies (mediapipe is installed ONLY for offline training-time 3D teacher distillation)
!apt-get -qq update && apt-get -qq install -y aria2 unzip
!pip install -q timm onnx onnxscript onnxruntime gradio opencv-python-headless scipy scikit-learn pandas matplotlib tqdm gdown mediapipe"""
        ),
    ]

    for rel_path in EMBED_FILES:
        content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        cells.append(_code_cell(f"%%writefile {rel_path}\n{content}"))

    cells.extend([
        _code_cell(
            """# 3. Quick option: verify the 23-DoF x 39-Muscle MyoHand solver & Newtonian mass scaling
import numpy as np
from src.biomechanics import DeviceMechanicsSpec, evaluate_hand_ergonomics

# Synthetic neutral open-hand 3D probe (right hand, meters)
pts = np.array([
    [0.000, 0.000, 0.000],
    [-0.028, 0.022, 0.014], [-0.044, 0.048, 0.020], [-0.052, 0.072, 0.024], [-0.056, 0.095, 0.026],
    [-0.024, 0.088, 0.004], [-0.026, 0.126, 0.008], [-0.026, 0.151, 0.012], [-0.026, 0.172, 0.016],
    [0.000, 0.092, 0.000], [0.000, 0.134, 0.005], [0.000, 0.161, 0.010], [0.000, 0.183, 0.015],
    [0.022, 0.086, 0.003], [0.024, 0.125, 0.008], [0.024, 0.150, 0.013], [0.024, 0.171, 0.017],
    [0.042, 0.076, 0.007], [0.046, 0.107, 0.012], [0.048, 0.126, 0.016], [0.049, 0.143, 0.020],
], dtype=np.float32)

for mass_g in (140.0, 200.0, 350.0, 520.0):
    ev = evaluate_hand_ergonomics(
        pts, handedness='right',
        device_spec=DeviceMechanicsSpec(mass_g=mass_g, overhang_ratio=0.22, width_ratio=0.95),
    )
    print(f'Mass {mass_g:5.1f}g -> Overall={ev.overall:.2f}/10 | CoM={ev.com_balance:.2f} | '
          f'Torque={ev.tipping_torque_nm:.4f} N*m | Clamp={ev.required_grip_force_n:.2f} N | Peak={ev.peak_mvc_pct:.1f}% MVC')"""
        ),
        _code_cell(
            """# 4. Full YOHO v1.0 Dataset Prep + Offline 3D/MyoHand Distillation + Stage 1 & Stage 2 Training + ONNX Export
# Adjust batch sizes & epochs for your Colab GPU (T4: bs=96, L4/A100: bs=128-192, H100: bs=192-256).
OUTPUT_DIR = '/content/yoho_v1_out'

!python -u scripts/h100_train_v1.py \\
    --data-root /content/data \\
    --output-dir {OUTPUT_DIR} \\
    --det-epochs 14 \\
    --det-batch-size 96 \\
    --biomech-epochs 16 \\
    --biomech-batch-size 96 \\
    --max-wild-crops 48000 \\
    --freihand-bg-versions 3 \\
    --stage all"""
        ),
        _code_cell(
            """# 5. Inspect summary metrics across FreiHAND Unseen Test, COCO-WholeBody Wild Val, and Stage-1 Detector Val
import json
from pathlib import Path

metrics_p = Path('/content/yoho_v1_out/metrics_v1.json')
if metrics_p.exists():
    print(json.dumps(json.loads(metrics_p.read_text()), indent=2))
!ls -lh /content/yoho_v1_out/*.onnx"""
        ),
        _code_cell(
            """# 6. Launch the 100% MediaPipe-free Gradio UI (or download both ONNX files)
# from google.colab import files
# files.download('/content/yoho_v1_out/yoho_det.onnx')
# files.download('/content/yoho_v1_out/yoho_biomech.onnx')

from src.app import GraspErgonomicsPredictor, build_gradio_demo

predictor = GraspErgonomicsPredictor(
    checkpoint_path='/content/yoho_v1_out/yoho_biomech.onnx',
    det_checkpoint_path='/content/yoho_v1_out/yoho_det.onnx',
)
demo = build_gradio_demo(predictor)
demo.launch(share=True, debug=False)"""
        ),
    ])

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    out_path = PROJECT_ROOT / "colab_train_and_demo.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[Build] Wrote pure-English v1.0 notebook ({len(cells)} cells) -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
