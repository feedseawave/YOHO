"""Few-shot lab subjective calibration script (30-100 lab photos -> 0-10 participant scale).

Once your human factors lab collects a small set of real photos (e.g., participants
holding smartphones/prototypes) paired with their subjective 0-10 comfort ratings:

CSV format (UTF-8):
    image_path,subject_id,subjective_score
    photos/phoneA_p01.jpg,P01,7.5
    photos/phoneB_p01.jpg,P01,4.0
    ...

Run:
    python -m src.calibrate \
        --checkpoint models/yoho_biomech.onnx \
        --csv lab_ratings.csv \
        --output outputs/run1/lab_calibrator.json

The generated JSON file can be passed directly into `src/app.py --calibrator ...`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from .app import GraspErgonomicsPredictor, extract_calibration_features


def calibrate(
    checkpoint_path: str | Path,
    csv_path: str | Path,
    output_path: str | Path,
    auto_crop: bool = True,
) -> None:
    df = pd.read_csv(csv_path)
    required_cols = {"image_path", "subject_id", "subjective_score"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            "CSV must contain columns: 'image_path', 'subject_id', and 'subjective_score' "
            "(subject_id is required for leakage-free GroupKFold cross-validation)."
        )

    predictor = GraspErgonomicsPredictor(checkpoint_path)
    csv_dir = Path(csv_path).parent

    feats: List[np.ndarray] = []
    targets: List[float] = []
    subjects: List[str] = []
    raw_overall: List[float] = []
    missing_count = 0
    rejected_count = 0

    for _, row in df.iterrows():
        img_p = Path(row["image_path"])
        if not img_p.is_absolute():
            img_p = csv_dir / img_p
        if not img_p.exists():
            print(f"[Warn] Skipping missing image: {img_p}")
            missing_count += 1
            continue

        img = Image.open(img_p).convert("RGB")
        res = predictor.predict(img, auto_crop=auto_crop, force_flip=False)

        # Never mix rejected (all-zero) predictions into calibration regression or baseline MAE
        if not res.get("valid_grasp", False):
            rejected_count += 1
            continue

        # Exact same fused 27-dim feature vector used by app.py at serving time
        vec = extract_calibration_features(res)
        feats.append(vec)
        targets.append(float(row["subjective_score"]))
        subjects.append(str(row["subject_id"]))
        raw_overall.append(float(vec[0]))

    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    g = np.asarray(subjects)
    raw = np.asarray(raw_overall, dtype=np.float64)
    total_seen = len(y) + rejected_count
    rejection_rate = float(rejected_count / max(total_seen, 1))

    if len(y) < 10:
        raise RuntimeError(
            f"Need at least 10 valid non-rejected rated images for calibration, found {len(y)} "
            f"(rejected={rejected_count}, missing={missing_count})."
        )

    unique_subjects = np.unique(g)
    if len(unique_subjects) < 2:
        raise RuntimeError(
            f"Need at least 2 distinct subject_id groups for leakage-free GroupKFold CV, found {len(unique_subjects)}."
        )

    raw_mae = float(np.mean(np.abs(raw - y)))
    raw_rho = float(spearmanr(raw, y).statistic) if np.std(raw) > 1e-6 else 0.0

    # Leakage-free subject-grouped cross-validation (no participant spans train and val)
    n_splits = min(5, len(unique_subjects))
    gkf = GroupKFold(n_splits=n_splits)
    alphas = np.logspace(-1, 3, 25)
    oof_preds = np.zeros_like(y)

    for tr_idx, va_idx in gkf.split(X, y, groups=g):
        reg = RidgeCV(alphas=alphas)
        reg.fit(X[tr_idx], y[tr_idx])
        oof_preds[va_idx] = np.clip(reg.predict(X[va_idx]), 0.0, 10.0)

    cal_mae = float(np.mean(np.abs(oof_preds - y)))
    cal_rho = float(spearmanr(oof_preds, y).statistic) if np.std(oof_preds) > 1e-6 else 0.0

    # Fit final calibrator on all valid lab samples
    final_reg = RidgeCV(alphas=alphas)
    final_reg.fit(X, y)

    payload = {
        "feature_schema": "fused_scores6_plus_joint_strain21",
        "feature_dim": int(X.shape[1]),
        "num_samples": int(len(y)),
        "num_subjects": int(len(unique_subjects)),
        "rejected_count": int(rejected_count),
        "rejection_rate": round(rejection_rate, 4),
        "cv_strategy": f"GroupKFold({n_splits})",
        "alpha": float(final_reg.alpha_),
        "coef": [float(c) for c in final_reg.coef_],
        "intercept": float(final_reg.intercept_),
        "cv_metrics": {
            "raw_mae": round(raw_mae, 3),
            "raw_spearman_rho": round(raw_rho, 3),
            "calibrated_cv_mae": round(cal_mae, 3),
            "calibrated_cv_spearman_rho": round(cal_rho, 3),
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[Calibrate] Saved calibrator to {output_path} (valid={len(y)}, rejected={rejected_count}, subjects={len(unique_subjects)})")
    print(f"  Raw model  -> MAE={raw_mae:.3f}, Spearman rho={raw_rho:.3f}")
    print(f"  Calibrated -> {n_splits}-Fold GroupKFold CV MAE={cal_mae:.3f}, Spearman rho={cal_rho:.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate 0-10 grasp comfort model to lab subjective ratings")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--csv", type=str, required=True, help="CSV with image_path,subject_id,subjective_score (0-10)")
    p.add_argument("--output", type=str, default="lab_calibrator.json")
    p.add_argument("--no-auto-crop", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    calibrate(args.checkpoint, args.csv, args.output, auto_crop=not args.no_auto_crop)
