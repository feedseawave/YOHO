"""Lightweight multi-task single-image vision model (YOHO v0.3) for 0-10 hand grasp ergonomics.

Default backbone: convnext_pico.d1_in1k (~8.71M total params; ~33.8 MB fp32 ONNX; ~15 ms CPU)

Outputs (single forward pass from one RGB image):
    - scores      : (B, 6) in [0, 10]
                    [overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]
    - joint_strain: (B, 21) in [0, 1] per-joint discomfort heatmap
    - joints_3d   : (B, 21, 3) palm-normalized 3D skeleton
    - joints_2d   : (B, 21, 2) in [0, 1] image-plane 21 keypoints (trained through phone occlusion!)
"""

from __future__ import annotations

from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn


DEFAULT_BACKBONE = "convnext_pico.d1_in1k"
NUM_SCORES = 6


class GraspErgonomicsNet(nn.Module):
    """CPU-friendly geometry-grounded multi-task model (~8.71M params with ConvNeXt-Pico)."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        head_dim: int = 128,
        num_scores: int = NUM_SCORES,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.head_dim = head_dim
        self.num_scores = num_scores

        extra_kwargs = {}
        if "vit" in backbone_name or "eva" in backbone_name or "dinov2" in backbone_name:
            extra_kwargs["dynamic_img_size"] = True

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
            **extra_kwargs,
        )
        feat_dim = int(self.backbone.num_features)

        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Head 1: Palm-normalized 3D hand skeleton (21 x 3 = 63)
        self.head_3d = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 21 * 3),
        )

        # Head 2: Image-plane 2D hand keypoints (21 x 2 = 42) in [0, 1]
        self.head_2d = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 21 * 2),
        )

        # Head 3: Per-joint discomfort strain (21,) in [0, 1]
        strain_in = head_dim + 21 * 3
        self.head_strain = nn.Sequential(
            nn.LayerNorm(strain_in),
            nn.Linear(strain_in, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 21),
        )

        # Head 4: 0-10 comfort scores [overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]
        comfort_in = head_dim + 21 * 3 + 21
        self.head_comfort = nn.Sequential(
            nn.LayerNorm(comfort_in),
            nn.Linear(comfort_in, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_scores),
        )

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw_feat = self.backbone(x)
        feat = self.proj(raw_feat)

        joints_3d_flat = self.head_3d(feat)
        joints_3d = joints_3d_flat.view(-1, 21, 3)

        joints_2d = torch.sigmoid(self.head_2d(feat)).view(-1, 21, 2)

        strain_in = torch.cat([feat, joints_3d_flat], dim=-1)
        joint_strain = torch.sigmoid(self.head_strain(strain_in))

        comfort_in = torch.cat([feat, joints_3d_flat, joint_strain], dim=-1)
        scores = torch.sigmoid(self.head_comfort(comfort_in)) * 10.0  # [0, 10]

        return {
            "scores": scores,             # (B, 6) in [0, 10]
            "joint_strain": joint_strain, # (B, 21) in [0, 1]
            "joints_3d": joints_3d,       # (B, 21, 3)
            "joints_2d": joints_2d,       # (B, 21, 2) in [0, 1]
        }


class GraspErgonomicsLoss(nn.Module):
    """Multi-task Huber loss with masked CoM-balance supervision on phone-occluded samples."""

    def __init__(
        self,
        w_overall: float = 2.4,
        w_subscores: float = 1.2,
        w_com: float = 1.8,
        w_strain: float = 2.0,
        w_3d: float = 1.8,
        w_2d: float = 2.5,
        subscore_weights: Tuple[float, float, float, float] = (1.5, 1.4, 1.3, 0.6),
    ) -> None:
        super().__init__()
        self.w_overall = w_overall
        self.w_subscores = w_subscores
        self.w_com = w_com
        self.w_strain = w_strain
        self.w_3d = w_3d
        self.w_2d = w_2d
        self.register_buffer(
            "sub_weights",
            torch.tensor(subscore_weights, dtype=torch.float32) / (sum(subscore_weights) / 4.0),
        )
        self.huber_score = nn.SmoothL1Loss(beta=0.5, reduction="none")
        self.huber_small = nn.SmoothL1Loss(beta=0.05)

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        gt_scores = batch["scores"]
        gt_strain = batch["joint_strain"]
        gt_3d = batch["joints_3d"]
        gt_2d = batch["joints_2d"]

        loss_overall = self.huber_score(preds["scores"][:, 0], gt_scores[:, 0]).mean() / 2.0
        sub_err = self.huber_score(preds["scores"][:, 1:5], gt_scores[:, 1:5])  # (B, 4)
        loss_sub = (sub_err * self.sub_weights).mean() / 2.0

        # Supervise CoM torque balance strictly on samples that contain a synthesized device
        has_com = batch.get("has_com_label", None)
        if preds["scores"].shape[1] >= 6 and gt_scores.shape[1] >= 6:
            com_err = self.huber_score(preds["scores"][:, 5], gt_scores[:, 5]) / 2.0
            if has_com is not None and float(has_com.sum().item()) > 0.0:
                loss_com = (com_err * has_com).sum() / has_com.sum().clamp_min(1.0)
            else:
                loss_com = com_err.mean() * 0.0
        else:
            loss_com = loss_overall * 0.0

        loss_strain = self.huber_small(preds["joint_strain"], gt_strain)
        loss_3d = self.huber_small(preds["joints_3d"], gt_3d)
        loss_2d = self.huber_small(preds["joints_2d"], gt_2d)

        total = (
            self.w_overall * loss_overall
            + self.w_subscores * loss_sub
            + self.w_com * loss_com
            + self.w_strain * loss_strain
            + self.w_3d * loss_3d
            + self.w_2d * loss_2d
        )
        return {
            "total": total,
            "overall": loss_overall.detach(),
            "subscores": loss_sub.detach(),
            "com_balance": loss_com.detach(),
            "strain": loss_strain.detach(),
            "joints_3d": loss_3d.detach(),
            "joints_2d": loss_2d.detach(),
        }
