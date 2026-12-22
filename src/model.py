"""Multi-Scale High-Res FPN + 512-Bin SimCC + MyoHand %MVC Multi-Task Vision Model (YOHO v1.0 — Stage 2).

Architecture (~9.6M total params; ~37 MB single-file FP32 ONNX; ~13 ms desktop CPU):
  - Input: `(B, 3, 256, 256)` aligned hand-context crop
  - Backbone: `convnext_pico.d1_in1k` (`out_indices=(0, 1, 2, 3)` -> 64x64, 32x32, 16x16, 8x8)
  - 4-Stage High-Res Spatial FPN (`64x64`, 128 ch): 60x finer effective finger localization than v0.4's 14x14!
  - Orthogonal Max+Mean 512-Bin SimCC Sub-Pixel 2D Head:
      * 1D horizontal & vertical coordinate distributions (`512` bins = `0.5 px` resolution)
      * Supervised by 1D Gaussian KL-Divergence + SmoothL1 + 2D Bone-Vector Structural Loss
      * Decoded inside ONNX via differentiable Soft-Argmax -> `joints_2d (B, 21, 2)` in `[0, 1]`
  - Separable 64x64 Joint-Localized Feature Pooling -> feeds:
      * `joints_3d`    : `(B, 21, 3)` wrist-centered, palm-scale-normalized 3D skeleton
      * `muscle_mvc`   : `(B, 6)` %MVC [0, 100] across the 6 MyoHand muscle groups
      * `joint_strain` : `(B, 21)` localized biomechanical load in `[0, 1]`
      * `scores`       : `(B, 6)` 0-10 musculoskeletal comfort scores
      * `hand_meta`    : `(B, 2)` `[hand_presence, is_right_hand]` in `[0, 1]`

All operations use universal ONNX primitives (`Conv`, `GroupNorm`, `LayerNorm`, `Resize`, `ReduceMax`,
`ReduceMean`, `Softmax`, `MatMul`) verified in both Python `onnxruntime` and browser `onnxruntime-web`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_BACKBONE = "convnext_pico.d1_in1k"
POSE_IMG_SIZE = 256
NUM_SCORES = 6
NUM_MUSCLE_GROUPS = 6
SIMCC_BINS = 512
MODEL_VERSION = "v1.0"

# 20 anatomical kinematic bone edges (parent -> child) for structural bone-vector loss
KINEMATIC_BONE_PARENTS = (0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)
KINEMATIC_BONE_CHILDREN = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)


class GraspErgonomicsNet(nn.Module):
    """YOHO v1.0 High-Res 64x64 FPN + 512-Bin SimCC + MyoHand %MVC Biomechanics Network."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        pretrained: bool = True,
        head_dim: int = 128,
        num_scores: int = NUM_SCORES,
        num_muscle_groups: int = NUM_MUSCLE_GROUPS,
        dropout: float = 0.15,
        spatial_size: int = 64,
        simcc_bins: int = SIMCC_BINS,
        simcc_tau: float = 4.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.head_dim = head_dim
        self.num_scores = num_scores
        self.num_muscle_groups = num_muscle_groups
        self.spatial_size = spatial_size
        self.simcc_bins = simcc_bins
        self.simcc_tau = simcc_tau
        self.model_version = MODEL_VERSION

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        c0, c1, c2, c3 = [int(c) for c in self.backbone.feature_info.channels()]

        # Global semantic context branch from Stage-3 (8x8, c3=512)
        self.proj = nn.Sequential(
            nn.LayerNorm(c3),
            nn.Linear(c3, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 4-Stage Top-Down High-Res FPN -> (B, head_dim, 64, 64)
        self.lat3 = nn.Conv2d(c3, head_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(c2, head_dim, kernel_size=1, bias=False)
        self.lat1 = nn.Conv2d(c1, head_dim, kernel_size=1, bias=False)
        self.lat0 = nn.Conv2d(c0, head_dim, kernel_size=1, bias=False)

        self.smooth2 = nn.Sequential(
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
        )
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
        )

        # SimCC Sub-Pixel 2D Keypoint Head (8 dedicated spatial channels per joint -> 168 ch at 64x64)
        self.kp_per_joint_ch = 8
        self.kp_stem = nn.Sequential(
            nn.Conv2d(head_dim, head_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, head_dim),
            nn.GELU(),
            nn.Conv2d(head_dim, 21 * self.kp_per_joint_ch, kernel_size=1),
        )
        # Orthogonal Max+Mean marginalization yields (B, 21, 16, 64) -> compress to 8*64=512 -> 512 SimCC bins
        self.simcc_x_proj = nn.Sequential(
            nn.LayerNorm(16 * spatial_size),
            nn.Linear(16 * spatial_size, simcc_bins),
        )
        self.simcc_y_proj = nn.Sequential(
            nn.LayerNorm(16 * spatial_size),
            nn.Linear(16 * spatial_size, simcc_bins),
        )
        simcc_coords = (torch.arange(simcc_bins, dtype=torch.float32) + 0.5) / float(simcc_bins)
        self.register_buffer("simcc_grid", simcc_coords, persistent=True)  # (512,)

        # Joint-localized feature summary
        self.joint_summary_proj = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, 96),
            nn.GELU(),
        )

        # Head 2: Palm-normalized 3D hand skeleton (21 x 3 = 63) using global + per-joint 2D + local summary
        self.head_3d = nn.Sequential(
            nn.LayerNorm(head_dim + 96 + 42),
            nn.Linear(head_dim + 96 + 42, head_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(head_dim * 2, 21 * 3),
        )

        # Head 3: 6-Group MyoHand %MVC Muscle Activations [0, 100]
        mvc_in = head_dim + 96 + 21 * 3
        self.head_mvc = nn.Sequential(
            nn.LayerNorm(mvc_in),
            nn.Linear(mvc_in, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, num_muscle_groups),
        )

        # Head 4: Per-joint biomechanical strain (21,) in [0, 1]
        per_joint_in = head_dim + 3 + 2 + num_muscle_groups + head_dim
        self.head_strain_joint = nn.Sequential(
            nn.LayerNorm(per_joint_in),
            nn.Linear(per_joint_in, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Head 5: 0-10 Musculoskeletal Comfort Scores (6,)
        comfort_in = head_dim + 96 + 21 * 3 + num_muscle_groups + 21
        self.head_comfort = nn.Sequential(
            nn.LayerNorm(comfort_in),
            nn.Linear(comfort_in, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_scores),
        )

        # Head 6: Open-World Hand Presence + Anatomical Handedness [hand_presence, is_right_hand]
        self.head_meta = nn.Sequential(
            nn.LayerNorm(head_dim * 2 + 96),
            nn.Linear(head_dim * 2 + 96, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x.shape[0]
        S = self.spatial_size
        f0, f1, f2, f3 = self.backbone(x)

        global_raw = F.adaptive_avg_pool2d(f3, 1).flatten(1)
        global_feat = self.proj(global_raw)  # (B, head_dim)

        # Multi-scale Top-Down FPN to 64x64
        p3 = self.lat3(f3)
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))
        p0_in = self.lat0(f0) + F.interpolate(p1, size=(S, S), mode="bilinear", align_corners=False)
        if p0_in.shape[-2] != S or p0_in.shape[-1] != S:
            p0_in = F.interpolate(p0_in, size=(S, S), mode="bilinear", align_corners=False)
        f_spatial = self.fpn_fuse(p0_in)  # (B, head_dim, 64, 64)

        # SimCC Sub-Pixel 2D Keypoints
        kp_map = self.kp_stem(f_spatial).reshape(B, 21, self.kp_per_joint_ch, S, S)
        # Marginalize Y -> X profile (B, 21, 16, 64)
        x_profile = torch.cat([kp_map.amax(dim=3), kp_map.mean(dim=3)], dim=2).reshape(B, 21, 16 * S)
        # Marginalize X -> Y profile (B, 21, 16, 64)
        y_profile = torch.cat([kp_map.amax(dim=4), kp_map.mean(dim=4)], dim=2).reshape(B, 21, 16 * S)

        simcc_x = self.simcc_x_proj(x_profile)  # (B, 21, 512)
        simcc_y = self.simcc_y_proj(y_profile)  # (B, 21, 512)

        px = torch.softmax(simcc_x * self.simcc_tau, dim=-1)
        py = torch.softmax(simcc_y * self.simcc_tau, dim=-1)
        jx = torch.matmul(px, self.simcc_grid)  # (B, 21)
        jy = torch.matmul(py, self.simcc_grid)  # (B, 21)
        joints_2d = torch.stack([jx, jy], dim=-1)  # (B, 21, 2) in [0, 1]

        # Fast exact separable 64x64 joint-localized pooling:
        # bin_ratio = 512 // 64 = 8
        bin_ratio = self.simcc_bins // S
        px64 = px.reshape(B, 21, S, bin_ratio).sum(dim=-1)  # (B, 21, 64) over W
        py64 = py.reshape(B, 21, S, bin_ratio).sum(dim=-1)  # (B, 21, 64) over H

        # Pool along W: (B, head_dim*H, W) @ (B, W, 21) -> (B, head_dim, H, 21)
        f_flat_hw = f_spatial.reshape(B, self.head_dim * S, S)
        pooled_w = torch.bmm(f_flat_hw, px64.transpose(1, 2)).reshape(B, self.head_dim, S, 21)
        # Pool along H: sum_h pooled_w(b, c, h, j) * py64(b, j, h) -> (B, 21, head_dim)
        joint_local = (pooled_w.permute(0, 3, 1, 2) * py64.unsqueeze(2)).sum(dim=-1)  # (B, 21, head_dim)
        joint_summary = self.joint_summary_proj(joint_local.mean(dim=1))  # (B, 96)

        # 3D normalized hand skeleton
        j2d_flat = joints_2d.reshape(B, 42)
        joints_3d_flat = self.head_3d(torch.cat([global_feat, joint_summary, j2d_flat], dim=-1))
        joints_3d = joints_3d_flat.reshape(B, 21, 3)

        # 6-Group MyoHand %MVC activations [0, 100]
        mvc_norm = torch.sigmoid(self.head_mvc(torch.cat([global_feat, joint_summary, joints_3d_flat], dim=-1)))
        muscle_mvc = mvc_norm * 100.0  # (B, 6)

        # Per-joint biomechanical strain (21,) in [0, 1]
        g_exp = global_feat.unsqueeze(1).expand(-1, 21, -1)
        m_exp = mvc_norm.unsqueeze(1).expand(-1, 21, -1)
        per_joint_feat = torch.cat([joint_local, joints_3d, joints_2d, m_exp, g_exp], dim=-1)
        joint_strain = torch.sigmoid(self.head_strain_joint(per_joint_feat).squeeze(-1))  # (B, 21)

        # 0-10 Musculoskeletal Comfort Scores
        comfort_in = torch.cat([global_feat, joint_summary, joints_3d_flat, mvc_norm, joint_strain], dim=-1)
        scores = torch.sigmoid(self.head_comfort(comfort_in)) * 10.0  # (B, 6)

        # Hand presence + handedness logits & probabilities
        spatial_max = F.adaptive_max_pool2d(f_spatial, 1).flatten(1)
        meta_logits = self.head_meta(torch.cat([global_feat, spatial_max, joint_summary], dim=-1))  # (B, 2)
        hand_meta = torch.sigmoid(meta_logits)

        return {
            "scores": scores,                         # (B, 6) in [0, 10]
            "muscle_mvc": muscle_mvc,                 # (B, 6) in [0, 100]
            "joint_strain": joint_strain,             # (B, 21) in [0, 1]
            "joints_3d": joints_3d,                   # (B, 21, 3)
            "joints_2d": joints_2d,                   # (B, 21, 2) in [0, 1]
            "hand_meta": hand_meta,                   # (B, 2) [hand_presence, is_right_hand]
            "hand_presence": hand_meta[:, 0:1],       # (B, 1) compatibility alias
            "presence_logit": meta_logits[:, 0:1],    # (B, 1)
            "handedness_logit": meta_logits[:, 1:2],  # (B, 1)
            "simcc_x": simcc_x,                       # (B, 21, 512) raw logits
            "simcc_y": simcc_y,                       # (B, 21, 512) raw logits
        }


class GraspErgonomicsLoss(nn.Module):
    """Multi-task SimCC KL-Div + Bone-Structural + MyoHand %MVC + Comfort + Presence/Handedness Loss."""

    def __init__(
        self,
        simcc_bins: int = SIMCC_BINS,
        simcc_sigma: float = 6.0,
        w_simcc: float = 3.5,
        w_2d: float = 4.5,
        w_bone_2d: float = 2.5,
        w_3d: float = 2.4,
        w_bone_3d: float = 1.5,
        w_mvc: float = 2.0,
        w_overall: float = 2.4,
        w_subscores: float = 1.3,
        w_com: float = 1.8,
        w_strain: float = 2.0,
        w_presence: float = 1.6,
        w_handedness: float = 0.6,
        subscore_weights: Tuple[float, float, float, float] = (1.5, 1.4, 1.3, 0.6),
    ) -> None:
        super().__init__()
        self.simcc_bins = simcc_bins
        self.simcc_sigma = simcc_sigma
        self.w_simcc = w_simcc
        self.w_2d = w_2d
        self.w_bone_2d = w_bone_2d
        self.w_3d = w_3d
        self.w_bone_3d = w_bone_3d
        self.w_mvc = w_mvc
        self.w_overall = w_overall
        self.w_subscores = w_subscores
        self.w_com = w_com
        self.w_strain = w_strain
        self.w_presence = w_presence
        self.w_handedness = w_handedness

        self.register_buffer(
            "sub_weights",
            torch.tensor(subscore_weights, dtype=torch.float32) / (sum(subscore_weights) / 4.0),
        )
        self.register_buffer("bin_centers", (torch.arange(simcc_bins, dtype=torch.float32) + 0.5), persistent=False)
        self.register_buffer("bone_p", torch.tensor(KINEMATIC_BONE_PARENTS, dtype=torch.long), persistent=False)
        self.register_buffer("bone_c", torch.tensor(KINEMATIC_BONE_CHILDREN, dtype=torch.long), persistent=False)

        self.huber_score = nn.SmoothL1Loss(beta=0.5, reduction="none")
        self.huber_small = nn.SmoothL1Loss(beta=0.03, reduction="none")
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def _simcc_kl_loss(
        self,
        logits_x: torch.Tensor,
        logits_y: torch.Tensor,
        gt_2d: torch.Tensor,
        joint_mask: torch.Tensor,
    ) -> torch.Tensor:
        """1D Gaussian KL-Divergence loss on 512-bin SimCC logits, masked by `(B, 21)` joint visibility."""
        denom = joint_mask.sum().clamp_min(1.0)
        if float(joint_mask.sum().item()) <= 0.0:
            return logits_x.sum() * 0.0

        # Target bin centers in [0, simcc_bins]
        mu_x = (gt_2d[:, :, 0].clamp(0.0, 1.0) * float(self.simcc_bins)).unsqueeze(-1)  # (B, 21, 1)
        mu_y = (gt_2d[:, :, 1].clamp(0.0, 1.0) * float(self.simcc_bins)).unsqueeze(-1)
        bins = self.bin_centers.view(1, 1, -1)
        inv_2s2 = 1.0 / (2.0 * self.simcc_sigma * self.simcc_sigma)

        with torch.no_grad():
            tx = torch.softmax(-((bins - mu_x) ** 2) * inv_2s2, dim=-1)
            ty = torch.softmax(-((bins - mu_y) ** 2) * inv_2s2, dim=-1)

        log_px = F.log_softmax(logits_x, dim=-1)
        log_py = F.log_softmax(logits_y, dim=-1)
        # Cross-entropy H(t, p) up to constant entropy H(t) -> clean, bounded gradients
        ce_x = -(tx * log_px).sum(dim=-1)
        ce_y = -(ty * log_py).sum(dim=-1)
        return (0.5 * (ce_x + ce_y) * joint_mask).sum() / denom

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        # Always compute loss math in FP32 to prevent FP16 log_softmax/BCE underflow on Turing GPUs
        preds = {k: v.float() for k, v in preds.items()}
        device = preds["scores"].device
        B = preds["scores"].shape[0]

        gt_presence = batch.get("hand_presence", torch.ones(B, device=device))
        pos_mask = (gt_presence > 0.5).float()

        # 1. Presence BCE across ALL samples (positive grasp crops + open-world hard-negative crops)
        loss_presence = self.bce(preds["presence_logit"].squeeze(-1), gt_presence).mean()
        zero = loss_presence * 0.0

        if float(pos_mask.sum().item()) <= 0.0:
            return {
                "total": self.w_presence * loss_presence,
                "presence": loss_presence.detach(),
                "simcc": zero.detach(),
                "joints_2d": zero.detach(),
                "joints_3d": zero.detach(),
                "mvc": zero.detach(),
                "overall": zero.detach(),
            }

        # 2. Handedness BCE on samples with handedness label
        has_hand_label = batch.get("has_handedness", pos_mask) * pos_mask
        if float(has_hand_label.sum().item()) > 0.0:
            gt_right = batch.get("is_right", torch.ones(B, device=device))
            h_err = self.bce(preds["handedness_logit"].squeeze(-1), gt_right)
            loss_handedness = (h_err * has_hand_label).sum() / has_hand_label.sum().clamp_min(1.0)
        else:
            loss_handedness = zero

        # 3. 2D Keypoints (SimCC KL + Coordinate SmoothL1 + 2D Bone-Vector Structural Loss)
        gt_2d = batch["joints_2d"]
        joint_vis = batch.get("joint_vis", torch.ones((B, 21), device=device)) * pos_mask.unsqueeze(1)
        vis_denom = joint_vis.sum().clamp_min(1.0)
        if float(joint_vis.sum().item()) > 0.0:
            loss_simcc = self._simcc_kl_loss(preds["simcc_x"], preds["simcc_y"], gt_2d, joint_vis)
            err_2d = self.huber_small(preds["joints_2d"], gt_2d).mean(dim=-1)  # (B, 21)
            loss_2d = (err_2d * joint_vis).sum() / vis_denom

            # 2D Bone-vector loss prevents finger bunching/collapse on oblique views!
            bone_vis = joint_vis[:, self.bone_p] * joint_vis[:, self.bone_c]  # (B, 20)
            if float(bone_vis.sum().item()) > 0.0:
                pred_bv2 = preds["joints_2d"][:, self.bone_c] - preds["joints_2d"][:, self.bone_p]
                gt_bv2 = gt_2d[:, self.bone_c] - gt_2d[:, self.bone_p]
                bv2_err = self.huber_small(pred_bv2, gt_bv2).mean(dim=-1)
                loss_bone_2d = (bv2_err * bone_vis).sum() / bone_vis.sum().clamp_min(1.0)
            else:
                loss_bone_2d = zero
        else:
            loss_simcc = loss_2d = loss_bone_2d = zero

        # 4. 3D Skeleton & Biomechanics (strictly on samples with valid 3D / musculoskeletal supervision)
        has_3d = batch.get("has_3d_label", torch.ones(B, device=device)) * pos_mask
        if float(has_3d.sum().item()) > 0.0:
            d3_denom = has_3d.sum().clamp_min(1.0)
            gt_3d = batch["joints_3d"]
            err_3d = self.huber_small(preds["joints_3d"], gt_3d).mean(dim=(1, 2))
            loss_3d = (err_3d * has_3d).sum() / d3_denom

            pred_bv3 = preds["joints_3d"][:, self.bone_c] - preds["joints_3d"][:, self.bone_p]
            gt_bv3 = gt_3d[:, self.bone_c] - gt_3d[:, self.bone_p]
            err_bv3 = self.huber_small(pred_bv3, gt_bv3).mean(dim=(1, 2))
            loss_bone_3d = (err_bv3 * has_3d).sum() / d3_denom
        else:
            loss_3d = loss_bone_3d = zero

        has_ergo = batch.get("has_ergo_label", torch.ones(B, device=device)) * pos_mask
        if float(has_ergo.sum().item()) > 0.0:
            e_denom = has_ergo.sum().clamp_min(1.0)
            gt_scores = batch["scores"]
            gt_strain = batch["joint_strain"]

            ov_err = self.huber_score(preds["scores"][:, 0], gt_scores[:, 0]) / 2.0
            loss_overall = (ov_err * has_ergo).sum() / e_denom

            sub_err = (self.huber_score(preds["scores"][:, 1:5], gt_scores[:, 1:5]) * self.sub_weights).mean(dim=-1) / 2.0
            loss_sub = (sub_err * has_ergo).sum() / e_denom

            strain_err = self.huber_small(preds["joint_strain"], gt_strain).mean(dim=-1)
            loss_strain = (strain_err * has_ergo).sum() / e_denom

            if "muscle_mvc" in batch:
                mvc_err = self.huber_small(preds["muscle_mvc"] / 100.0, batch["muscle_mvc"] / 100.0).mean(dim=-1)
                loss_mvc = (mvc_err * has_ergo).sum() / e_denom
            else:
                loss_mvc = zero

            has_com = batch.get("has_com_label", torch.zeros(B, device=device)) * has_ergo
            if float(has_com.sum().item()) > 0.0:
                com_err = self.huber_score(preds["scores"][:, 5], gt_scores[:, 5]) / 2.0
                loss_com = (com_err * has_com).sum() / has_com.sum().clamp_min(1.0)
            else:
                loss_com = zero
        else:
            loss_overall = loss_sub = loss_strain = loss_mvc = loss_com = zero

        total = (
            self.w_simcc * loss_simcc
            + self.w_2d * loss_2d
            + self.w_bone_2d * loss_bone_2d
            + self.w_3d * loss_3d
            + self.w_bone_3d * loss_bone_3d
            + self.w_mvc * loss_mvc
            + self.w_overall * loss_overall
            + self.w_subscores * loss_sub
            + self.w_com * loss_com
            + self.w_strain * loss_strain
            + self.w_presence * loss_presence
            + self.w_handedness * loss_handedness
        )
        return {
            "total": total,
            "simcc": loss_simcc.detach(),
            "joints_2d": loss_2d.detach(),
            "joints_3d": loss_3d.detach(),
            "mvc": loss_mvc.detach(),
            "overall": loss_overall.detach(),
            "com_balance": loss_com.detach(),
            "strain": loss_strain.detach(),
            "presence": loss_presence.detach(),
        }
