"""Lightweight multi-task single-image vision model (YOHO v0.4) with Spatial FPN + DSNT Keypoints.

Architecture (~9.0M total params; ~35 MB single-file FP32 ONNX; ~12-15 ms CPU):
  - Backbone: `convnext_pico.d1_in1k` (`features_only=True`, stages 2 & 3 -> 14x14 & 7x7 spatial maps)
  - Spatial FPN (14x14, 128 ch): preserves exact spatial coordinates instead of destroying them with GAP!
  - Translation-Equivariant DSNT 2D Head: 21 spatial soft-argmax heatmaps -> exact `(B, 21, 2)` keypoints
    anywhere in the frame (centered, corner, tilted, or occluded).
  - Joint-Attention Local Feature Pooling: each of the 21 joints aggregates local spatial features around
    its predicted heatmap location to drive sharper per-joint `joint_strain` and `scores`.
  - Native `hand_presence` Head: `(B, 1)` confidence in `[0, 1]` trained with hard negatives to cleanly
    refuse non-hand images instead of hallucinating skeletons.

All operations use universal ONNX opset-17 primitives (Conv2d, GroupNorm, Resize/Bilinear, Softmax, MatMul,
GlobalAveragePool, GlobalMaxPool) for seamless execution in both Python `onnxruntime` and `onnxruntime-web`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_BACKBONE = "convnext_pico.d1_in1k"
NUM_SCORES = 6
MODEL_VERSION = "v0.4"


class GraspErgonomicsNet(nn.Module):
    """CPU-friendly Spatial FPN + DSNT multi-task grasp ergonomics network (~9.0M params)."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        head_dim: int = 128,
        num_scores: int = NUM_SCORES,
        dropout: float = 0.18,
        spatial_size: int = 14,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.head_dim = head_dim
        self.num_scores = num_scores
        self.spatial_size = spatial_size
        self.model_version = MODEL_VERSION

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3),
        )
        ch2, ch3 = [int(c) for c in self.backbone.feature_info.channels()]

        # Global context branch from deep stage-3 features (ch3 -> head_dim)
        self.proj = nn.Sequential(
            nn.LayerNorm(ch3),
            nn.Linear(ch3, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Lightweight Spatial FPN fusing Stage-3 (7x7) + Stage-2 (14x14) -> (B, head_dim, 14, 14)
        self.lat3 = nn.Conv2d(ch3, head_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(ch2, head_dim, kernel_size=1, bias=False)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
        )

        # Head 1 (DSNT 2D Keypoints): 21 spatial heatmaps -> differentiable soft-argmax in [0, 1]
        self.head_2d_hm = nn.Conv2d(head_dim, 21, kernel_size=1)
        coords = (torch.arange(spatial_size, dtype=torch.float32) + 0.5) / float(spatial_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(-1), persistent=True)  # (S*S,)
        self.register_buffer("grid_y", gy.reshape(-1), persistent=True)  # (S*S,)

        # Joint-attention pooled summary
        self.joint_summary_proj = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, 64),
            nn.GELU(),
        )

        # Head 2: Palm-normalized 3D hand skeleton (21 x 3 = 63)
        self.head_3d = nn.Sequential(
            nn.Linear(head_dim + 64, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 21 * 3),
        )

        # Head 3: Per-joint strain using joint-localized spatial features + 3D/2D coords + global context
        per_joint_in = head_dim + 3 + 2 + head_dim
        self.head_strain_joint = nn.Sequential(
            nn.LayerNorm(per_joint_in),
            nn.Linear(per_joint_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Head 4: 0-10 comfort scores [overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance]
        comfort_in = head_dim + 64 + 21 * 3 + 21
        self.head_comfort = nn.Sequential(
            nn.LayerNorm(comfort_in),
            nn.Linear(comfort_in, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_scores),
        )

        # Head 5: Native hand presence / validity confidence logit (rejects non-hand images cleanly!)
        self.head_presence = nn.Sequential(
            nn.LayerNorm(head_dim * 2),
            nn.Linear(head_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f2, f3 = self.backbone(x)  # f2: (B, 256, 14, 14), f3: (B, 512, 7, 7)

        # Global semantic context
        global_raw = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        global_feat = self.proj(global_raw)  # (B, head_dim)

        # Spatial FPN at 14x14 resolution
        p3_up = F.interpolate(self.lat3(f3), size=(self.spatial_size, self.spatial_size), mode="bilinear", align_corners=False)
        p2 = self.lat2(f2)
        if p2.shape[-2] != self.spatial_size or p2.shape[-1] != self.spatial_size:
            p2 = F.interpolate(p2, size=(self.spatial_size, self.spatial_size), mode="bilinear", align_corners=False)
        f_spatial = self.fpn_fuse(p3_up + p2)  # (B, head_dim, 14, 14)

        # DSNT 2D keypoints via spatial soft-argmax
        hm_logits = self.head_2d_hm(f_spatial)               # (B, 21, 14, 14)
        hm_flat = torch.softmax(hm_logits.flatten(2), dim=-1)  # (B, 21, 196)
        jx = torch.matmul(hm_flat, self.grid_x)              # (B, 21)
        jy = torch.matmul(hm_flat, self.grid_y)              # (B, 21)
        joints_2d = torch.stack([jx, jy], dim=-1)            # (B, 21, 2) in [0, 1]

        # Spatial variance of each heatmap (for sharp unimodal regularization during training)
        dx = self.grid_x.view(1, 1, -1) - jx.unsqueeze(-1)
        dy = self.grid_y.view(1, 1, -1) - jy.unsqueeze(-1)
        hm_var = (hm_flat * (dx * dx + dy * dy)).sum(dim=-1)  # (B, 21)

        # Joint-attention local feature pooling: (B, 21, 196) @ (B, 196, head_dim) -> (B, 21, head_dim)
        f_sp_seq = f_spatial.flatten(2).transpose(1, 2)
        joint_local = torch.bmm(hm_flat, f_sp_seq)           # (B, 21, head_dim)
        joint_summary = self.joint_summary_proj(joint_local.mean(dim=1))  # (B, 64)

        # 3D hand skeleton
        joints_3d_flat = self.head_3d(torch.cat([global_feat, joint_summary], dim=-1))
        joints_3d = joints_3d_flat.view(-1, 21, 3)

        # Per-joint strain from joint-localized features + 3D/2D + global context
        g_exp = global_feat.unsqueeze(1).expand(-1, 21, -1)
        per_joint_feat = torch.cat([joint_local, joints_3d, joints_2d, g_exp], dim=-1)  # (B, 21, 2*head_dim+5)
        joint_strain = torch.sigmoid(self.head_strain_joint(per_joint_feat).squeeze(-1))  # (B, 21)

        # 0-10 comfort scores
        comfort_in = torch.cat([global_feat, joint_summary, joints_3d_flat, joint_strain], dim=-1)
        scores = torch.sigmoid(self.head_comfort(comfort_in)) * 10.0  # (B, 6)

        # Native hand presence confidence
        spatial_max = F.adaptive_max_pool2d(f_spatial, 1).flatten(1)
        presence_logit = self.head_presence(torch.cat([global_feat, spatial_max], dim=-1))  # (B, 1)
        hand_presence = torch.sigmoid(presence_logit)

        return {
            "scores": scores,                 # (B, 6) in [0, 10]
            "joint_strain": joint_strain,     # (B, 21) in [0, 1]
            "joints_3d": joints_3d,           # (B, 21, 3)
            "joints_2d": joints_2d,           # (B, 21, 2) in [0, 1]
            "hand_presence": hand_presence,   # (B, 1) in [0, 1]
            "presence_logit": presence_logit, # (B, 1) raw logit
            "hm_var": hm_var,                 # (B, 21) spatial variance
        }


class GraspErgonomicsLoss(nn.Module):
    """Multi-task Huber + BCE presence loss + DSNT variance regularization (strictly masked by hand_presence)."""

    def __init__(
        self,
        w_overall: float = 2.4,
        w_subscores: float = 1.2,
        w_com: float = 1.8,
        w_strain: float = 2.0,
        w_3d: float = 1.8,
        w_2d: float = 3.2,
        w_presence: float = 1.2,
        w_hm_var: float = 0.6,
        subscore_weights: Tuple[float, float, float, float] = (1.5, 1.4, 1.3, 0.6),
    ) -> None:
        super().__init__()
        self.w_overall = w_overall
        self.w_subscores = w_subscores
        self.w_com = w_com
        self.w_strain = w_strain
        self.w_3d = w_3d
        self.w_2d = w_2d
        self.w_presence = w_presence
        self.w_hm_var = w_hm_var
        self.register_buffer(
            "sub_weights",
            torch.tensor(subscore_weights, dtype=torch.float32) / (sum(subscore_weights) / 4.0),
        )
        self.huber_score = nn.SmoothL1Loss(beta=0.5, reduction="none")
        self.huber_small = nn.SmoothL1Loss(beta=0.05, reduction="none")
        self.bce_presence = nn.BCEWithLogitsLoss()

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        gt_scores = batch["scores"]
        gt_strain = batch["joint_strain"]
        gt_3d = batch["joints_3d"]
        gt_2d = batch["joints_2d"]
        gt_presence = batch.get("hand_presence", torch.ones(gt_scores.shape[0], device=gt_scores.device))

        pos_mask = (gt_presence > 0.5).float()  # (B,)
        pos_denom = pos_mask.sum().clamp_min(1.0)
        has_pos = float(pos_mask.sum().item()) > 0.0

        # 1. Presence BCE across ALL samples (pos + neg)
        loss_presence = self.bce_presence(preds["presence_logit"].squeeze(-1), gt_presence)

        if has_pos:
            # 2. Positive-masked comfort scores
            ov_err = self.huber_score(preds["scores"][:, 0], gt_scores[:, 0]) / 2.0
            loss_overall = (ov_err * pos_mask).sum() / pos_denom

            sub_err = (self.huber_score(preds["scores"][:, 1:5], gt_scores[:, 1:5]) * self.sub_weights).mean(dim=-1) / 2.0
            loss_sub = (sub_err * pos_mask).sum() / pos_denom

            # 3. CoM torque balance strictly on positive samples containing a device
            has_com = batch.get("has_com_label", None)
            if has_com is not None:
                com_mask = pos_mask * has_com
                if float(com_mask.sum().item()) > 0.0:
                    com_err = self.huber_score(preds["scores"][:, 5], gt_scores[:, 5]) / 2.0
                    loss_com = (com_err * com_mask).sum() / com_mask.sum().clamp_min(1.0)
                else:
                    loss_com = loss_presence * 0.0
            else:
                loss_com = loss_presence * 0.0

            # 4. Positive-masked strain, 3D, 2D, and DSNT spatial sharpness regularization
            strain_err = self.huber_small(preds["joint_strain"], gt_strain).mean(dim=-1)
            loss_strain = (strain_err * pos_mask).sum() / pos_denom

            err_3d = self.huber_small(preds["joints_3d"], gt_3d).mean(dim=(1, 2))
            loss_3d = (err_3d * pos_mask).sum() / pos_denom

            err_2d = self.huber_small(preds["joints_2d"], gt_2d).mean(dim=(1, 2))
            loss_2d = (err_2d * pos_mask).sum() / pos_denom

            # Encourage sharp heatmaps (penalize variance above ~0.04^2 = 0.0016)
            var_excess = F.relu(preds["hm_var"] - 0.0016).mean(dim=-1)
            loss_hm_var = (var_excess * pos_mask).sum() / pos_denom
        else:
            zero = loss_presence * 0.0
            loss_overall = loss_sub = loss_com = loss_strain = loss_3d = loss_2d = loss_hm_var = zero

        total = (
            self.w_overall * loss_overall
            + self.w_subscores * loss_sub
            + self.w_com * loss_com
            + self.w_strain * loss_strain
            + self.w_3d * loss_3d
            + self.w_2d * loss_2d
            + self.w_presence * loss_presence
            + self.w_hm_var * loss_hm_var
        )
        return {
            "total": total,
            "overall": loss_overall.detach(),
            "subscores": loss_sub.detach(),
            "com_balance": loss_com.detach(),
            "strain": loss_strain.detach(),
            "joints_3d": loss_3d.detach(),
            "joints_2d": loss_2d.detach(),
            "presence": loss_presence.detach(),
        }
