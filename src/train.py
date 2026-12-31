"""Standalone training and evaluation script for YOHO v1.0 (SimCC + MyoHand 39-Muscle %MVC).

For full multi-dataset H100/A100 training (Stage-1 `yoho_det.onnx` + Stage-2 `yoho_biomech.onnx`
with COCO 2017 + COCO-WholeBody + offline 3D distillation + FreiHAND), see `scripts/h100_train_v1.py`.

Example (Stage-2 SimCC + MyoHand Biomechanics on FreiHAND):
    python -m src.train \
        --data-root /content/data/freihand \
        --output-dir outputs/yoho_v1_0 \
        --epochs 22 \
        --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FreiHANDErgonomicsDataset
from .ergonomics import SUBSCORE_NAMES
from .model import DEFAULT_BACKBONE, MODEL_VERSION, POSE_IMG_SIZE, GraspErgonomicsLoss, GraspErgonomicsNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: GraspErgonomicsNet,
    loader: DataLoader,
    criterion: GraspErgonomicsLoss,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_mvc_p: List[np.ndarray] = []
    all_mvc_t: List[np.ndarray] = []
    all_has_ergo: List[np.ndarray] = []
    all_has_com: List[np.ndarray] = []
    all_pres_pred: List[np.ndarray] = []
    all_pres_gt: List[np.ndarray] = []
    all_pres_valid: List[np.ndarray] = []
    total_loss_weighted = 0.0
    total_samples = 0
    strain_err_sum = 0.0
    ergo_count = 0
    joint2d_err_sum = 0.0
    joint2d_vis_sum = 0.0

    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in tqdm(loader, desc="Validating", leave=False):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bsz = int(batch["image"].shape[0])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch["image"])
            losses = criterion(out, batch)

        # Sample-weighted val_loss (prevents tail batch overweighting when drop_last=False)
        total_loss_weighted += float(losses["total"].item()) * bsz
        total_samples += bsz

        pres_gt = batch.get("hand_presence", torch.ones(bsz, device=device)).float()
        pres_valid = batch.get("presence_valid", torch.ones(bsz, device=device)).float()
        pos = pres_gt > 0.5
        has_ergo = (batch.get("has_ergo_label", pres_gt).float() > 0.5) & pos
        n_ergo = int(has_ergo.sum().item())
        if n_ergo > 0:
            strain_err_sum += float(
                torch.abs(out["joint_strain"][has_ergo].float() - batch["joint_strain"][has_ergo].float())
                .mean(dim=-1)
                .sum()
                .item()
            )
            ergo_count += n_ergo

        # Strictly mask 2D keypoint MAE by joint_vis * pos_mask (identical to h100_train_v1.py)
        jvis = batch.get("joint_vis", torch.ones((bsz, 21), device=device)).float() * pos.float().unsqueeze(1)
        vis_sum = float(jvis.sum().item())
        if vis_sum > 0.0:
            err_2d = torch.abs(out["joints_2d"].float() - batch["joints_2d"].float()).mean(dim=-1)
            joint2d_err_sum += float((err_2d * jvis).sum().item())
            joint2d_vis_sum += vis_sum

        all_preds.append(out["scores"].float().cpu().numpy())
        all_targets.append(batch["scores"].float().cpu().numpy())
        all_mvc_p.append(out["muscle_mvc"].float().cpu().numpy())
        all_mvc_t.append(batch["muscle_mvc"].float().cpu().numpy())
        all_has_ergo.append(has_ergo.float().cpu().numpy())
        if "has_com_label" in batch:
            all_has_com.append(batch["has_com_label"].float().cpu().numpy())
        all_pres_pred.append(out["hand_meta"][:, 0].float().cpu().numpy())
        all_pres_gt.append(pres_gt.float().cpu().numpy())
        all_pres_valid.append(pres_valid.float().cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    mvc_p_np = np.concatenate(all_mvc_p, axis=0)
    mvc_t_np = np.concatenate(all_mvc_t, axis=0)
    has_ergo_np = np.concatenate(all_has_ergo, axis=0) > 0.5
    has_com_np = np.concatenate(all_has_com, axis=0) if all_has_com else None
    pres_pred_np = np.concatenate(all_pres_pred, axis=0)
    pres_gt_np = np.concatenate(all_pres_gt, axis=0)
    pres_valid_np = np.concatenate(all_pres_valid, axis=0) > 0.5

    pos_mask = pres_gt_np >= 0.5
    p_ergo = preds_np[has_ergo_np]
    t_ergo = targets_np[has_ergo_np]
    diff = p_ergo - t_ergo

    pres_acc = (
        float(np.mean((pres_pred_np[pres_valid_np] >= 0.5) == pos_mask[pres_valid_np]))
        if np.any(pres_valid_np)
        else 0.0
    )
    ergo_coverage = float(np.sum(has_ergo_np) / max(int(np.sum(pos_mask)), 1))

    metrics: Dict[str, float] = {
        "val_loss": total_loss_weighted / max(total_samples, 1),
        "presence_acc": pres_acc,
        "ergo_eval_coverage": round(ergo_coverage, 4),
        "overall_mae": float(np.mean(np.abs(diff[:, 0]))) if len(diff) > 0 else 0.0,
        "overall_rmse": float(np.sqrt(np.mean(diff[:, 0] ** 2))) if len(diff) > 0 else 0.0,
        "mvc_mae_pct": float(np.mean(np.abs(mvc_p_np[has_ergo_np] - mvc_t_np[has_ergo_np]))) if len(diff) > 0 else 0.0,
        "strain_mae": strain_err_sum / max(ergo_count, 1),
        "joints_2d_mae": joint2d_err_sum / max(joint2d_vis_sum, 1.0),
    }
    if len(p_ergo) > 1 and np.std(p_ergo[:, 0]) > 1e-6 and np.std(t_ergo[:, 0]) > 1e-6:
        metrics["overall_pearson_r"] = float(pearsonr(p_ergo[:, 0], t_ergo[:, 0]).statistic)
        metrics["overall_spearman_rho"] = float(spearmanr(p_ergo[:, 0], t_ergo[:, 0]).statistic)
    else:
        metrics["overall_pearson_r"] = 0.0
        metrics["overall_spearman_rho"] = 0.0

    com_ergo = has_com_np[has_ergo_np] if (has_com_np is not None and len(diff) > 0) else None
    for i, name in enumerate(SUBSCORE_NAMES[: preds_np.shape[1]]):
        if len(diff) == 0:
            metrics[f"mae_{name}"] = 0.0
        elif name == "com_balance" and com_ergo is not None and np.any(com_ergo > 0.5):
            metrics[f"mae_{name}"] = float(np.mean(np.abs(diff[com_ergo > 0.5, i])))
        else:
            metrics[f"mae_{name}"] = float(np.mean(np.abs(diff[:, i])))
    return metrics


def plot_history(history: List[Dict[str, float]], out_path: Path) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s")
    axes[0].set_title(f"YOHO {MODEL_VERSION} SimCC + MyoHand Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["overall_mae"] for h in history], label="Val Overall MAE (0-10)", marker="o")
    axes[1].plot(epochs, [h["overall_spearman_rho"] for h in history], label="Val Spearman rho", marker="s")
    axes[1].set_title("Validation 0-10 Musculoskeletal Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] YOHO {MODEL_VERSION} | Device={device} | AMP={amp_dtype} | Backbone={args.backbone}")
    bg_versions = tuple(range(args.num_bg_versions))

    train_ds = FreiHANDErgonomicsDataset(
        data_root=args.data_root,
        split="train",
        img_size=args.img_size,
        bg_versions=bg_versions,
        phone_prob=args.phone_prob,
        neg_prob=args.neg_prob,
        max_samples=args.max_train_samples,
    )
    val_ds = FreiHANDErgonomicsDataset(
        data_root=args.data_root,
        split="val",
        img_size=args.img_size,
        bg_versions=(0,),
        eval_phone_prob=0.55,
        eval_neg_prob=0.10,
        max_samples=args.max_val_samples,
    )
    effective_workers = min(args.num_workers, max(1, os.cpu_count() or 2))
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=effective_workers, pin_memory=use_amp, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=effective_workers, pin_memory=use_amp,
    )

    model = GraspErgonomicsNet(backbone_name=args.backbone, pretrained=True, head_dim=args.head_dim, dropout=args.dropout).to(device)
    total_params, trainable_params = model.count_parameters()
    print(f"[Train] Parameters: total={total_params / 1e6:.2f}M, trainable={trainable_params / 1e6:.2f}M")
    criterion = GraspErgonomicsLoss().to(device)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr * 0.30}, {"params": head_params, "lr": args.lr}],
        weight_decay=args.weight_decay,
    )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    best_mae = float("inf")
    history: List[Dict[str, float]] = []
    best_ckpt_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                preds = model(batch["image"])
                losses = criterion(preds, batch)
                loss = losses["total"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        train_loss = running_loss / max(n_batches, 1)
        val_metrics = evaluate(model, val_loader, criterion, device, use_amp=use_amp)
        elapsed = time.time() - t0

        record = {"epoch": epoch, "train_loss": round(train_loss, 5), "elapsed_sec": round(elapsed, 1), **{k: round(v, 5) for k, v in val_metrics.items()}}
        history.append(record)

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] train_loss={train_loss:.4f} | "
            f"Val MAE={val_metrics['overall_mae']:.3f} | MVC_MAE={val_metrics['mvc_mae_pct']:.2f}% | "
            f"2D_MAE={val_metrics['joints_2d_mae']:.4f} | PresAcc={val_metrics['presence_acc']:.3f} | "
            f"Spearman={val_metrics['overall_spearman_rho']:.3f} ({elapsed:.1f}s)"
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_version": MODEL_VERSION,
            "backbone_name": args.backbone,
            "head_dim": args.head_dim,
            "num_scores": model.num_scores,
            "img_size": args.img_size,
            "spatial_size": model.spatial_size,
            "simcc_bins": model.simcc_bins,
            "best_mae": min(best_mae, val_metrics["overall_mae"]),
            "val_metrics": val_metrics,
            "model_state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, output_dir / "last_model.pt")
        if val_metrics["overall_mae"] < best_mae:
            best_mae = val_metrics["overall_mae"]
            torch.save(ckpt_payload, best_ckpt_path)
            print(f"  -> Saved new best checkpoint to {best_ckpt_path} (MAE={best_mae:.3f})")

        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        plot_history(history, output_dir / "training_curves.png")

    return best_ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOHO v1.0 SimCC + MyoHand Model")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/yoho_v1_0")
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=POSE_IMG_SIZE)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--num-bg-versions", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--phone-prob", type=float, default=0.65)
    parser.add_argument("--neg-prob", type=float, default=0.10)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
