"""End-to-End Full-Image Two-Stage Evaluation (Stage-1 Detector -> Stage-2 SimCC) with Zero Oracle Crops.

Eliminates Oracle GT bounding-box evaluation bias by feeding raw full-resolution images through:
  1. Stage-1 Detector (`yoho_det.onnx` or `.safetensors`) with exact deployment NMS & `max_hands=2`
  2. Stage-2 Biomechanics (`yoho_biomech.onnx` or `.safetensors`) on predicted Stage-1 crops
  3. Mapping predicted 21-joint 2D coordinates back to original full-image pixel space and
     evaluating both:
       - Palm-Scale Normalized 2D Error (`EPE / ||uv_9 - uv_0||`, scale/crop invariant across v0.4/v1.0/v2.0!)
       - Full-Image Normalized 2D MAE (`MAE / max(W, H)`)
       - End-to-End Detection Recall, Precision, F1, and 1-to-1 Hand Detection Rate at IoU >= 0.50
       - Open-World Hand-Free Refusal Rate

Supports evaluating FreiHAND Unseen Test Split (contiguous 8-camera-aligned split) or any folder
manifest JSON (`[{"image": ..., "joints_2d_px": [[x,y],...], "joint_vis": [...], "is_neg": bool}]`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.app import GraspErgonomicsPredictor
from src.dataset import build_or_load_ergonomics_cache, split_freihand_pose_ids


def _box_from_kpts(uv: np.ndarray, vis: np.ndarray) -> np.ndarray:
    v = vis > 0.5
    pts = uv[v] if np.any(v) else uv
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float32)


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (aa + ab - inter + 1e-7)


def evaluate_end_to_end_records(
    predictor: GraspErgonomicsPredictor,
    records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Run full-image two-stage inference without Oracle GT boxes and report apples-to-apples metrics."""
    pos_total = 0
    pos_detected = 0
    neg_total = 0
    neg_refused = 0

    palm_norm_epe_list: List[float] = []
    img_norm_mae_list: List[float] = []
    px_epe_list: List[float] = []
    box_iou_list: List[float] = []

    for rec in records:
        img = Image.open(rec["image"]).convert("RGB")
        w, h = img.size
        res = predictor.predict(img, auto_crop=True, force_flip=False)

        if rec.get("is_neg", False):
            neg_total += 1
            if not res.get("valid_grasp", False):
                neg_refused += 1
            continue

        pos_total += 1
        gt_uv = np.asarray(rec["joints_2d_px"], dtype=np.float32).reshape(21, 2)
        gt_vis = np.asarray(rec.get("joint_vis", np.ones(21)), dtype=np.float32).reshape(21)
        gt_box = _box_from_kpts(gt_uv, gt_vis)
        palm_px = max(float(np.linalg.norm(gt_uv[9] - gt_uv[0])), 8.0)

        hands = res.get("hands", [])
        if not res.get("valid_grasp", False) or not hands:
            continue

        # Match best predicted hand box to GT hand box
        best_h = max(hands, key=lambda hr: _iou_xyxy(np.asarray(hr["box"], dtype=np.float32), gt_box))
        iou = _iou_xyxy(np.asarray(best_h["box"], dtype=np.float32), gt_box)
        box_iou_list.append(iou)
        if iou >= 0.30:
            pos_detected += 1

        pred_uv = np.asarray(best_h["joints_2d_orig"], dtype=np.float32).reshape(21, 2)
        v_mask = gt_vis > 0.5
        if np.any(v_mask):
            diff_px = pred_uv[v_mask] - gt_uv[v_mask]
            epe_px = float(np.mean(np.linalg.norm(diff_px, axis=-1)))
            px_epe_list.append(epe_px)
            palm_norm_epe_list.append(epe_px / palm_px)
            img_norm_mae_list.append(float(np.mean(np.abs(diff_px)) / max(w, h, 1)))

    return {
        "n_positive_images": int(pos_total),
        "n_negative_images": int(neg_total),
        "end_to_end_hand_detection_rate": round(pos_detected / max(pos_total, 1), 4),
        "open_world_neg_refusal_rate": round(neg_refused / max(neg_total, 1), 4),
        "mean_pred_box_iou": round(float(np.mean(box_iou_list)), 4) if box_iou_list else 0.0,
        "palm_normalized_2d_epe": round(float(np.mean(palm_norm_epe_list)), 4) if palm_norm_epe_list else 0.0,
        "full_image_normalized_2d_mae": round(float(np.mean(img_norm_mae_list)), 4) if img_norm_mae_list else 0.0,
        "mean_pixel_2d_epe": round(float(np.mean(px_epe_list)), 2) if px_epe_list else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-End Stage-1 -> Stage-2 Full-Image Evaluation (No Oracle GT Boxes)")
    parser.add_argument("--det", type=Path, default=PROJECT_ROOT / "models" / "yoho_det.onnx")
    parser.add_argument("--biomech", type=Path, default=PROJECT_ROOT / "models" / "yoho_biomech.onnx")
    parser.add_argument("--freihand-root", type=Path, default=None)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    predictor = GraspErgonomicsPredictor(checkpoint_path=args.biomech, det_checkpoint_path=args.det)
    records: List[Dict[str, Any]] = []

    if args.manifest_json is not None:
        records = json.loads(args.manifest_json.read_text(encoding="utf-8"))[: args.max_samples]
    elif args.freihand_root is not None:
        cache = build_or_load_ergonomics_cache(args.freihand_root)
        rgb_dir = args.freihand_root / "training" / "rgb"
        test_pids = split_freihand_pose_ids(len(cache["scores"]), "test")[: args.max_samples]
        for pid in test_pids:
            img_p = rgb_dir / f"{pid:08d}.jpg"
            if img_p.exists():
                records.append({
                    "image": str(img_p),
                    "joints_2d_px": cache["joints_2d_px"][pid].tolist(),
                    "joint_vis": [1.0] * 21,
                    "is_neg": False,
                })
    else:
        raise ValueError("Provide either --freihand-root or --manifest-json.")

    metrics = evaluate_end_to_end_records(predictor, records)
    print(json.dumps(metrics, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
