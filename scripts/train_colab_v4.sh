#!/usr/bin/env bash
# YOHO (You Only Hold Once) v0.4 — One-Command GPU Training, Test Eval & Single-File ONNX Export
set -e

DATA_DIR="${DATA_DIR:-/content/data/freihand}"
OUT_DIR="${OUT_DIR:-/content/YOHO/outputs/yoho_v0_4}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
BG_VERSIONS="${BG_VERSIONS:-3}"

echo "=== [YOHO v0.4] GPU Environment ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== [YOHO v0.4] Installing dependencies ==="
pip install -q timm onnx onnxscript onnxruntime opencv-python-headless scipy scikit-learn pandas matplotlib tqdm

echo "=== [YOHO v0.4] Preparing FreiHAND dataset (3.7 GB) ==="
mkdir -p "${DATA_DIR}"
if [ ! -f "${DATA_DIR}/training_xyz.json" ]; then
  wget -c -q https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip -O /content/FreiHAND_pub_v2.zip
  unzip -q /content/FreiHAND_pub_v2.zip -d "${DATA_DIR}"
  rm -f /content/FreiHAND_pub_v2.zip
fi
ls -lh "${DATA_DIR}/training_xyz.json"

echo "=== [YOHO v0.4] Training ConvNeXt-Pico Spatial FPN + DSNT (9.12M) for ${EPOCHS} epochs ==="
PYTHONPATH="$(pwd)" python -m src.train \
  --data-root "${DATA_DIR}" \
  --output-dir "${OUT_DIR}" \
  --backbone convnext_pico.d1_in1k \
  --head-dim 128 \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr 4.5e-4 \
  --weight-decay 2e-2 \
  --dropout 0.18 \
  --num-bg-versions "${BG_VERSIONS}" \
  --phone-prob 0.65 \
  --neg-prob 0.14 \
  --num-workers 4

echo "=== [YOHO v0.4] Evaluating on Unseen Test Split & Exporting Single-File FP32 ONNX ==="
PYTHONPATH="$(pwd)" python -m src.export_onnx \
  --checkpoint "${OUT_DIR}/best_model.pt" \
  --output "${OUT_DIR}/yoho_v0_4.onnx"

PYTHONPATH="$(pwd)" python - <<PY
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.dataset import FreiHANDErgonomicsDataset
from src.model import GraspErgonomicsLoss, GraspErgonomicsNet
from src.train import evaluate

out_dir = Path("${OUT_DIR}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
model = GraspErgonomicsNet(
    ckpt.get("backbone_name", "convnext_pico.d1_in1k"),
    pretrained=False,
    head_dim=int(ckpt.get("head_dim", 128)),
    num_scores=int(ckpt.get("num_scores", 6)),
).to(device)
model.load_state_dict(ckpt["model_state_dict"])

test_loader = DataLoader(
    FreiHANDErgonomicsDataset("${DATA_DIR}", split="test", bg_versions=(0,), eval_phone_prob=0.55, eval_neg_prob=0.12),
    batch_size=128, shuffle=False, num_workers=4, pin_memory=True,
)
tm = evaluate(model, test_loader, GraspErgonomicsLoss().to(device), device, use_amp=(device.type == "cuda"))
(out_dir / "test_metrics.json").write_text(json.dumps({k: round(v, 4) for k, v in tm.items()}, indent=2))
print("[YOHO v0.4 UNSEEN TEST]", json.dumps({k: round(v, 4) for k, v in tm.items()}, indent=2))
PY

echo "=== [YOHO v0.4] DONE! ONNX saved at ${OUT_DIR}/yoho_v0_4.onnx ==="
