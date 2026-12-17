"""Build a single self-contained Google Colab notebook embedding all src/*.py files.

When run on Google Colab, this notebook writes all `src/` modules into `/content/YOHO`,
downloads FreiHAND_pub_v2.zip (3.7 GB), trains the 9.12M ConvNeXt-Pico Spatial FPN + DSNT
YOHO v0.4 model for 20 epochs, evaluates on the unseen test split, exports a single-file
FP32 ONNX (~35.4 MB, ~11 ms on CPU without PyTorch), and optionally launches the Gradio UI.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_FILES = [
    "src/__init__.py",
    "src/ergonomics.py",
    "src/phone_aug.py",
    "src/dataset.py",
    "src/model.py",
    "src/train.py",
    "src/export_onnx.py",
    "src/calibrate.py",
    "src/app.py",
]


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()[:-1]] + ([text.splitlines()[-1]] if text.splitlines() else []),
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
            """# YOHO (You Only Hold Once) v0.4 — Single & Dual-Hand Grasp Ergonomics Evaluator

- **Architecture**: `convnext_pico.d1_in1k` + Spatial FPN (`14x14` + `7x7`) + translation-equivariant **DSNT 2D Heatmap Soft-Argmax** + joint-attention pooling + native **`hand_presence` refusal head** (**9.12M parameters**), exported as a single self-contained **FP32 ONNX (~35.4 MB)** that runs in **~11 ms/hand on standard CPUs** without PyTorch.
- **Self-Contained Notebook**: Running the cells below writes all `src/` modules into `/content/YOHO`, downloads `FreiHAND_pub_v2.zip` (3.7 GB), precomputes 0–10 biomechanical labels, trains YOHO v0.4 for 20 epochs with 3D-perspective bright/dark smartphone occlusion, sharp real-photo hard negatives, and CoM torque balance, evaluates on the unseen test split, and exports `yoho_v0_4.onnx`."""
        ),
        _code_cell(
            """# 1. Check GPU environment and initialize working directory
!nvidia-smi

import os
from pathlib import Path

WORK_DIR = Path('/content/YOHO')
(WORK_DIR / 'src').mkdir(parents=True, exist_ok=True)
os.chdir(WORK_DIR)
print('Work dir:', os.getcwd())"""
        ),
        _code_cell(
            """# 2. Install dependencies (Colab pre-installs PyTorch + CUDA; onnxscript enables single-file ONNX export)
!pip install -q timm onnx onnxscript onnxruntime gradio opencv-python-headless scipy scikit-learn pandas matplotlib tqdm"""
        ),
    ]

    # Embed each src/*.py cleanly via %%writefile
    for rel_path in SRC_FILES:
        content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        cells.append(_code_cell(f"%%writefile {rel_path}\n{content}"))

    cells.extend([
        _code_cell(
            """# 3. Download and extract FreiHAND_pub_v2.zip (3.7 GB) to Colab local SSD
from pathlib import Path

DATA_DIR = Path('/content/data/freihand')
DATA_DIR.mkdir(parents=True, exist_ok=True)

if not (DATA_DIR / 'training_xyz.json').exists():
    !wget -c https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip -O /content/FreiHAND_pub_v2.zip
    !unzip -q /content/FreiHAND_pub_v2.zip -d /content/data/freihand
    !rm -f /content/FreiHAND_pub_v2.zip
    print('FreiHAND downloaded and extracted successfully.')
else:
    print('FreiHAND already prepared; skipping download.')

!ls -lh /content/data/freihand | head -n 12"""
        ),
        _code_cell(
            """# 4. Precompute 0-10 heuristic biomechanical proxy labels & visualize score distribution
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.dataset import build_or_load_ergonomics_cache

cache = build_or_load_ergonomics_cache('/content/data/freihand')
scores = cache['scores'][:, 0]

plt.figure(figsize=(7, 3.2))
plt.hist(scores, bins=30, color='#2563eb', alpha=0.85, edgecolor='white')
plt.title(f'FreiHAND 0-10 Comfort Distribution (mean={scores.mean():.2f}, std={scores.std():.2f})')
plt.xlabel('Overall Comfort Score (0 - 10)')
plt.ylabel('Unique Poses')
plt.grid(alpha=0.3)
plt.show()

order = np.argsort(scores)
show_ids = list(order[:4]) + list(order[-4:])
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, pid in zip(axes.flat, show_ids):
    img = cv2.cvtColor(cv2.imread(f'/content/data/freihand/training/rgb/{pid:08d}.jpg'), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.set_title(f'ID {pid} | {scores[pid]:.1f}/10', fontsize=10)
    ax.axis('off')
plt.suptitle('Top: Low Comfort (High Strain)  |  Bottom: High Comfort (Neutral)', fontsize=12)
plt.tight_layout()
plt.show()"""
        ),
        _code_cell(
            """# 5. Train YOHO v0.4 on GPU (9.12M params, Spatial FPN + DSNT, 65% 3D-perspective phone aug, 14% hard negatives, 20 epochs)
OUTPUT_DIR = '/content/YOHO/outputs/yoho_v0_4'

!python -m src.train \\
    --data-root /content/data/freihand \\
    --output-dir {OUTPUT_DIR} \\
    --backbone convnext_pico.d1_in1k \\
    --head-dim 128 \\
    --epochs 20 \\
    --batch-size 128 \\
    --lr 4.5e-4 \\
    --weight-decay 2e-2 \\
    --dropout 0.18 \\
    --num-bg-versions 3 \\
    --phone-prob 0.65 \\
    --neg-prob 0.14 \\
    --num-workers 4"""
        ),
        _code_cell(
            """# 6. Inspect training curves, evaluate on unseen test split, and export single-file FP32 ONNX (yoho_v0_4.onnx)
import json, torch
from pathlib import Path
from torch.utils.data import DataLoader
from IPython.display import Image as IPImage, display
from src.dataset import FreiHANDErgonomicsDataset
from src.model import GraspErgonomicsLoss, GraspErgonomicsNet
from src.train import evaluate

with open(f'{OUTPUT_DIR}/history.json') as f:
    hist = json.load(f)
best = min(hist, key=lambda r: r['overall_mae'])
print('Best Val Epoch Summary:', json.dumps(best, indent=2))
display(IPImage(filename=f'{OUTPUT_DIR}/training_curves.png'))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt = torch.load(f'{OUTPUT_DIR}/best_model.pt', map_location=device, weights_only=False)
m = GraspErgonomicsNet(ckpt.get('backbone_name', 'convnext_pico.d1_in1k'), pretrained=False, head_dim=int(ckpt.get('head_dim', 128)), num_scores=int(ckpt.get('num_scores', 6))).to(device)
m.load_state_dict(ckpt['model_state_dict'])
test_loader = DataLoader(FreiHANDErgonomicsDataset('/content/data/freihand', split='test', bg_versions=(0,), eval_phone_prob=0.55, eval_neg_prob=0.12), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
tm = evaluate(m, test_loader, GraspErgonomicsLoss().to(device), device, use_amp=(device.type == 'cuda'))
tm_rounded = {k: round(v, 4) for k, v in tm.items()}
Path(f'{OUTPUT_DIR}/test_metrics.json').write_text(json.dumps(tm_rounded, indent=2))
print('[YOHO v0.4 UNSEEN TEST]', json.dumps(tm_rounded, indent=2))

!python -m src.export_onnx \\
    --checkpoint {OUTPUT_DIR}/best_model.pt \\
    --output {OUTPUT_DIR}/yoho_v0_4.onnx"""
        ),
        _code_cell(
            """# 7. Launch interactive Gradio demo (or uncomment below to directly download yoho_v0_4.onnx)
# from google.colab import files
# files.download(f'{OUTPUT_DIR}/yoho_v0_4.onnx')

from src.app import GraspErgonomicsPredictor, build_gradio_demo

predictor = GraspErgonomicsPredictor(f'{OUTPUT_DIR}/yoho_v0_4.onnx')
demo = build_gradio_demo(predictor)
demo.launch(share=True, debug=False)"""
        ),
    ])

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    out_path = PROJECT_ROOT / "colab_train_and_demo.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[Build] Wrote self-contained notebook ({len(cells)} cells) -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
