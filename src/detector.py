"""Pure-ONNX Open-World Hand & Handheld-Device Anchor-Free Detector (YOHO v2.0 — Stage 1).

Self-owned, Apache-2.0-backbone (`mobilenetv3_large_100.ra_in1k`) anchor-free PANet detector:
  - Input : `(B, 3, 384, 384)` ImageNet-normalized letterboxed RGB tensor
  - v2.0 Class-Decoupled Output (`class_decoupled=True`, default):
      `detections` `(B, 3024, 10)` in `[0, 1]` letterbox space:
      `[hand_x1, hand_y1, hand_x2, hand_y2, hand_score, dev_x1, dev_y1, dev_x2, dev_y2, dev_score]`
      Eliminates cross-class box-regression & center-assignment contention when hands and handheld
      devices overlap concentrically.
  - Legacy v1.0 Output (`class_decoupled=False`, backward-compatible with v1.0 weights):
      `detections` `(B, 3024, 6)`: `[x1, y1, x2, y2, hand_score, device_score]`
  - Loss: Per-class Task-Aligned Quality Focal Loss (QFL) + GIoU Loss with non-zero floor on
      zero-IoU small-target anchors, unclamped raw coordinates in `forward_raw()`, and FP32 box
      decoding immune to BF16 quantization and FP16 softplus overflow.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DET_IMG_SIZE: int = 384
DET_BACKBONE: str = "mobilenetv3_large_100.ra_in1k"
DET_STRIDES: Tuple[int, int, int] = (8, 16, 32)  # Grid sizes: 48x48 (2304), 24x24 (576), 12x12 (144) -> 3024 cells


class _ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, g: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class YOHODetectorNet(nn.Module):
    """Lightweight Anchor-Free Bi-Directional FPN Detector for `hand` + `device`."""

    def __init__(
        self,
        backbone_name: str = DET_BACKBONE,
        pretrained: bool = True,
        fpn_dim: int = 96,
        num_classes: int = 2,
        img_size: int = DET_IMG_SIZE,
        class_decoupled: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.fpn_dim = fpn_dim
        self.num_classes = num_classes
        self.img_size = img_size
        self.class_decoupled = class_decoupled

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3, 4),  # strides 8, 16, 32
        )
        c3, c4, c5 = [int(c) for c in self.backbone.feature_info.channels()]

        # Lateral 1x1 projections
        self.lat3 = _ConvBNAct(c3, fpn_dim, k=1)
        self.lat4 = _ConvBNAct(c4, fpn_dim, k=1)
        self.lat5 = _ConvBNAct(c5, fpn_dim, k=1)

        # Top-down refinement (P5 -> P4 -> P3)
        self.td4 = _ConvBNAct(fpn_dim, fpn_dim, k=3)
        self.td3 = _ConvBNAct(fpn_dim, fpn_dim, k=3)

        # Bottom-up PANet pathway (P3 -> N4 -> N5) for large macro close-up hands & phones
        self.down3 = _ConvBNAct(fpn_dim, fpn_dim, k=3, s=2)
        self.bu4 = _ConvBNAct(fpn_dim, fpn_dim, k=3)
        self.down4 = _ConvBNAct(fpn_dim, fpn_dim, k=3, s=2)
        self.bu5 = _ConvBNAct(fpn_dim, fpn_dim, k=3)

        # Decoupled classification & box regression towers per FPN scale
        self.cls_towers = nn.ModuleList([
            nn.Sequential(_ConvBNAct(fpn_dim, fpn_dim, k=3), _ConvBNAct(fpn_dim, fpn_dim, k=3))
            for _ in range(3)
        ])
        self.reg_towers = nn.ModuleList([
            nn.Sequential(_ConvBNAct(fpn_dim, fpn_dim, k=3), _ConvBNAct(fpn_dim, fpn_dim, k=3))
            for _ in range(3)
        ])
        reg_out_ch = (4 * num_classes) if class_decoupled else 4
        self.cls_preds = nn.ModuleList([nn.Conv2d(fpn_dim, num_classes, kernel_size=1) for _ in range(3)])
        self.reg_preds = nn.ModuleList([nn.Conv2d(fpn_dim, reg_out_ch, kernel_size=1) for _ in range(3)])
        self.reg_scales = nn.ParameterList([nn.Parameter(torch.ones(1, dtype=torch.float32)) for _ in range(3)])

        # Initialize focal classification bias to prior p=0.01 -> clean low false-positive start
        prior_bias = -4.595  # log(0.01 / 0.99)
        for m in self.cls_preds:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, prior_bias)
        for m in self.reg_preds:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 1.5)

        # Precompute static anchor-center grid & stride vector for 384x384 -> 3024 points
        centers_list = []
        strides_list = []
        for s in DET_STRIDES:
            g = img_size // s
            ys = (torch.arange(g, dtype=torch.float32) + 0.5) * float(s)
            xs = (torch.arange(g, dtype=torch.float32) + 0.5) * float(s)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            centers_list.append(torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))
            strides_list.append(torch.full((g * g, 1), float(s), dtype=torch.float32))
        self.register_buffer("grid_centers_px", torch.cat(centers_list, dim=0), persistent=True)  # (N, 2)
        self.register_buffer("grid_strides_px", torch.cat(strides_list, dim=0), persistent=True)  # (N, 1)

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward_raw(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return unclamped FP32 `(cls_logits (B, N, C), boxes_norm)` for training loss & decoding.

        When `class_decoupled=True`, `boxes_norm` has shape `(B, N, C, 4)`; otherwise `(B, N, 4)`.
        Coordinates are NOT clamped to `[0, 1]` here so out-of-bounds border anchors preserve exact
        non-zero GIoU gradients from step 0. All box decoding runs in FP32 to prevent BF16 2 px
        step quantization and FP16 softplus overflow.
        """
        f3, f4, f5 = self.backbone(x)
        p5 = self.lat5(f5)
        p4 = self.td4(self.lat4(f4) + F.interpolate(p5, size=f4.shape[-2:], mode="nearest"))
        p3 = self.td3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="nearest"))

        n3 = p3
        n4 = self.bu4(p4 + self.down3(n3))
        n5 = self.bu5(p5 + self.down4(n4))

        raw_cls_list = []
        raw_reg_list = []
        for idx, feat in enumerate((n3, n4, n5)):
            raw_cls_list.append(self.cls_preds[idx](self.cls_towers[idx](feat)))
            raw_reg_list.append(self.reg_preds[idx](self.reg_towers[idx](feat)))

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            cls_outs = []
            reg_outs = []
            for idx, (c_logit, r_raw) in enumerate(zip(raw_cls_list, raw_reg_list)):
                r_dist = F.softplus(r_raw.float() * self.reg_scales[idx].float())
                cls_outs.append(c_logit.float().flatten(2).transpose(1, 2))  # (B, H*W, C)
                reg_outs.append(r_dist.flatten(2).transpose(1, 2))           # (B, H*W, 4*C or 4)

            cls_logits = torch.cat(cls_outs, dim=1)                          # (B, N, C)
            strides_f = self.grid_strides_px.float().unsqueeze(0)            # (1, N, 1)
            cx = self.grid_centers_px[:, 0].float().view(1, -1)
            cy = self.grid_centers_px[:, 1].float().view(1, -1)
            inv_sz = 1.0 / float(self.img_size)

            if self.class_decoupled:
                B, N, _ = cls_logits.shape
                ltrb_px = torch.cat(reg_outs, dim=1).reshape(B, N, self.num_classes, 4) * strides_f.unsqueeze(-1)
                cx_c = cx.unsqueeze(-1)
                cy_c = cy.unsqueeze(-1)
                x1 = (cx_c - ltrb_px[:, :, :, 0]) * inv_sz
                y1 = (cy_c - ltrb_px[:, :, :, 1]) * inv_sz
                x2 = (cx_c + ltrb_px[:, :, :, 2]) * inv_sz
                y2 = (cy_c + ltrb_px[:, :, :, 3]) * inv_sz
                boxes_norm = torch.stack([x1, y1, x2, y2], dim=-1)           # (B, N, C, 4)
            else:
                ltrb_px = torch.cat(reg_outs, dim=1) * strides_f             # (B, N, 4)
                x1 = (cx - ltrb_px[:, :, 0]) * inv_sz
                y1 = (cy - ltrb_px[:, :, 1]) * inv_sz
                x2 = (cx + ltrb_px[:, :, 2]) * inv_sz
                y2 = (cy + ltrb_px[:, :, 3]) * inv_sz
                boxes_norm = torch.stack([x1, y1, x2, y2], dim=-1)           # (B, N, 4)
        return cls_logits, boxes_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ONNX inference entry point: clamped `[0, 1]` boxes + sigmoid scores.

        - `class_decoupled=True`: `(B, N, C*5)` `[h_x1..h_y2, h_sc, d_x1..d_y2, d_sc]`
        - `class_decoupled=False`: `(B, N, 6)` `[x1, y1, x2, y2, hand_sc, device_sc]`
        """
        cls_logits, boxes_norm = self.forward_raw(x)
        scores = torch.sigmoid(cls_logits)
        boxes_clamped = boxes_norm.clamp(0.0, 1.0)
        if self.class_decoupled:
            per_cls = torch.cat([boxes_clamped, scores.unsqueeze(-1)], dim=-1)  # (B, N, C, 5)
            return per_cls.flatten(2)                                           # (B, N, C*5)
        return torch.cat([boxes_clamped, scores], dim=-1)


def box_iou_pairwise(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise IoU between `(N, 4)` and `(M, 4)` `[x1, y1, x2, y2]` boxes."""
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0))[:, None]
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0))[None, :]
    return inter / (area1 + area2 - inter + eps)


def giou_loss_aligned(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> Tuple[torch.Tensor, torch.Tensor]:
    """Elementwise `(1 - GIoU, IoU)` between aligned `(K, 4)` predicted and target `[x1, y1, x2, y2]` boxes."""
    ix1 = torch.maximum(pred[:, 0], target[:, 0])
    iy1 = torch.maximum(pred[:, 1], target[:, 1])
    ix2 = torch.minimum(pred[:, 2], target[:, 2])
    iy2 = torch.minimum(pred[:, 3], target[:, 3])
    iw = (ix2 - ix1).clamp(min=0.0)
    ih = (iy2 - iy1).clamp(min=0.0)
    inter = iw * ih

    ap = (pred[:, 2] - pred[:, 0]).clamp(min=0.0) * (pred[:, 3] - pred[:, 1]).clamp(min=0.0)
    at = (target[:, 2] - target[:, 0]).clamp(min=0.0) * (target[:, 3] - target[:, 1]).clamp(min=0.0)
    union = ap + at - inter + eps
    iou = inter / union

    cx1 = torch.minimum(pred[:, 0], target[:, 0])
    cy1 = torch.minimum(pred[:, 1], target[:, 1])
    cx2 = torch.maximum(pred[:, 2], target[:, 2])
    cy2 = torch.maximum(pred[:, 3], target[:, 3])
    c_area = (cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0) + eps
    giou = iou - (c_area - union) / c_area
    return 1.0 - giou, iou


class YOHODetectorLoss(nn.Module):
    """Per-Class Task-Aligned QFL + GIoU Loss with Non-Zero Floor for Zero-IoU Anchors."""

    def __init__(
        self,
        topk: int = 11,
        qfl_beta: float = 2.0,
        w_qfl: float = 1.5,
        w_giou: float = 2.2,
        min_reg_weight: float = 0.10,
        min_cls_quality: float = 0.05,
    ) -> None:
        super().__init__()
        self.topk = topk
        self.qfl_beta = qfl_beta
        self.w_qfl = w_qfl
        self.w_giou = w_giou
        self.min_reg_weight = min_reg_weight
        self.min_cls_quality = min_cls_quality

    def _assign_and_accumulate(
        self,
        cls_logits_b: torch.Tensor,
        pred_boxes_b: torch.Tensor,
        gt_b: torch.Tensor,
        gt_l: torch.Tensor,
        target_scores_b: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        k_top: int,
        class_id: int | None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        """Run vectorized Top-K center assignment on one class (decoupled) or all classes (legacy)."""
        device = cls_logits_b.device
        N = cls_logits_b.shape[0]
        M = gt_b.shape[0]
        in_box = (
            (cx >= gt_b[:, 0].unsqueeze(0))
            & (cx <= gt_b[:, 2].unsqueeze(0))
            & (cy >= gt_b[:, 1].unsqueeze(0))
            & (cy <= gt_b[:, 3].unsqueeze(0))
        )  # (N, M)

        with torch.no_grad():
            probs = torch.sigmoid(cls_logits_b)  # (N, C)
            cls_p = probs[:, class_id : class_id + 1].expand(N, M) if class_id is not None else probs[:, gt_l]
            ious = box_iou_pairwise(pred_boxes_b, gt_b).clamp(min=0.0, max=1.0)  # (N, M)
            align = torch.where(
                in_box,
                (cls_p.clamp(min=1e-6) ** 0.5) * (ious ** 1.5) + 1e-4,
                torch.zeros_like(ious),
            )
            no_in = ~in_box.any(dim=0, keepdim=True)  # (1, M)
            gcx = 0.5 * (gt_b[:, 0] + gt_b[:, 2]).unsqueeze(0)
            gcy = 0.5 * (gt_b[:, 1] + gt_b[:, 3]).unsqueeze(0)
            inv_d2 = 1e-6 / (1.0 + (cx - gcx) ** 2 + (cy - gcy) ** 2)
            score_mat = torch.where(no_in, inv_d2, align)

            top_vals, top_idx = torch.topk(score_mat, k=k_top, dim=0, largest=True)
            pos_mask = torch.zeros((N, M), dtype=torch.bool, device=device)
            row_rank = torch.arange(k_top, device=device).unsqueeze(1)
            valid_top = (top_vals > 0.0) & ((~no_in) | (row_rank < 3))
            pos_mask.scatter_(0, top_idx, valid_top)

            any_pos = pos_mask.any(dim=1)
            masked_ious = torch.where(pos_mask, ious + 1e-5, torch.zeros_like(ious))
            best_gt = masked_ious.argmax(dim=1)

        fg_idx = torch.nonzero(any_pos, as_tuple=False).squeeze(1)
        if fg_idx.shape[0] == 0:
            return [], [], torch.zeros((), dtype=torch.float32, device=device)

        matched_gt_idx = best_gt[fg_idx]
        matched_boxes = gt_b[matched_gt_idx]
        g_loss, real_iou = giou_loss_aligned(pred_boxes_b[fg_idx], matched_boxes)

        # Non-zero floor guarantees GIoU pulls non-overlapping (IoU==0) & fallback tiny-target anchors
        # and prevents positive foreground anchors from being inverted into pure negative QFL targets.
        quality = real_iou.detach().clamp(0.0, 1.0)
        cls_target = quality.clamp(min=self.min_cls_quality)
        reg_weight = quality.clamp(min=self.min_reg_weight)

        if class_id is not None:
            target_scores_b[fg_idx, class_id] = cls_target
        else:
            matched_labels = gt_l[matched_gt_idx]
            target_scores_b[fg_idx, matched_labels] = cls_target

        return [g_loss * reg_weight], [reg_weight], cls_target.sum()

    def forward(
        self,
        cls_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_boxes_list: List[torch.Tensor],
        gt_labels_list: List[torch.Tensor],
        grid_centers_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute QFL + GIoU across a batch containing 0..M ground-truth boxes per image (FP32-safe)."""
        cls_logits = cls_logits.float()
        pred_boxes = pred_boxes.float()
        B, N, C = cls_logits.shape
        device = cls_logits.device
        is_decoupled = pred_boxes.ndim == 4
        target_scores = torch.zeros((B, N, C), dtype=torch.float32, device=device)

        giou_losses: List[torch.Tensor] = []
        giou_weights: List[torch.Tensor] = []
        num_fg = torch.zeros((), dtype=torch.float32, device=device)
        cx = grid_centers_norm[:, 0].float().unsqueeze(1)  # (N, 1)
        cy = grid_centers_norm[:, 1].float().unsqueeze(1)  # (N, 1)
        k_top = min(self.topk, N)

        for b in range(B):
            gt_b = gt_boxes_list[b].float()
            gt_l = gt_labels_list[b].long()
            if gt_b.shape[0] == 0:
                continue

            if is_decoupled:
                # Independent per-class Top-K assignment: concentric hand & device boxes NEVER cancel each other!
                for c in range(C):
                    c_mask = gt_l == c
                    if not bool(c_mask.any().item()):
                        continue
                    gl, gw, fg_c = self._assign_and_accumulate(
                        cls_logits[b],
                        pred_boxes[b, :, c, :],
                        gt_b[c_mask],
                        gt_l[c_mask],
                        target_scores[b],
                        cx,
                        cy,
                        k_top,
                        class_id=c,
                    )
                    giou_losses.extend(gl)
                    giou_weights.extend(gw)
                    num_fg = num_fg + fg_c
            else:
                gl, gw, fg_c = self._assign_and_accumulate(
                    cls_logits[b],
                    pred_boxes[b],
                    gt_b,
                    gt_l,
                    target_scores[b],
                    cx,
                    cy,
                    k_top,
                    class_id=None,
                )
                giou_losses.extend(gl)
                giou_weights.extend(gw)
                num_fg = num_fg + fg_c

        pred_prob = torch.sigmoid(cls_logits)
        scale_factor = torch.abs(target_scores - pred_prob) ** self.qfl_beta
        bce = F.binary_cross_entropy_with_logits(cls_logits, target_scores, reduction="none")
        denom = num_fg.clamp(min=1.0)
        loss_qfl = (bce * scale_factor).sum() / denom

        if giou_losses:
            loss_giou = torch.cat(giou_losses).sum() / torch.cat(giou_weights).sum().clamp(min=1e-4)
        else:
            loss_giou = loss_qfl * 0.0

        total = self.w_qfl * loss_qfl + self.w_giou * loss_giou
        return {
            "total": total,
            "qfl": loss_qfl.detach(),
            "giou": loss_giou.detach(),
        }


def letterbox_for_detector(
    img_rgb: np.ndarray,
    det_size: int = DET_IMG_SIZE,
    pad_val: int = 114,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Letterbox an RGB image to `(det_size, det_size)` preserving exact aspect ratio."""
    h, w = img_rgb.shape[:2]
    scale = min(float(det_size) / max(h, 1), float(det_size) / max(w, 1))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((det_size, det_size, 3), pad_val, dtype=np.uint8)
    pad_x = (det_size - nw) // 2
    pad_y = (det_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    meta = {
        "orig_w": float(w),
        "orig_h": float(h),
        "scale": scale,
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
        "det_size": float(det_size),
    }
    return canvas, meta


def _nms_boxes_np(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float, max_keep: int) -> List[int]:
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size > 0 and len(keep) < max_keep:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-7)
        order = rest[iou <= iou_thresh]
    return keep


def decode_detector_outputs(
    raw_dets: np.ndarray,
    meta: Dict[str, float],
    hand_thresh: float = 0.34,
    device_thresh: float = 0.30,
    nms_iou: float = 0.45,
    max_hands: int = 2,
    max_devices: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decode v2.0 `(B, N, 10)` decoupled or legacy v1.0 `(B, N, 6)` ONNX detector output to pixel boxes."""
    arr = raw_dets[0] if raw_dets.ndim == 3 else raw_dets
    det_sz = meta["det_size"]
    pad_x, pad_y, scale = meta["pad_x"], meta["pad_y"], meta["scale"]
    orig_w, orig_h = meta["orig_w"], meta["orig_h"]
    is_decoupled = arr.shape[1] >= 10

    def map_boxes(raw_b: np.ndarray) -> np.ndarray:
        b = np.empty((raw_b.shape[0], 4), dtype=np.float32)
        b[:, 0] = np.clip((raw_b[:, 0] * det_sz - pad_x) / scale, 0.0, orig_w)
        b[:, 1] = np.clip((raw_b[:, 1] * det_sz - pad_y) / scale, 0.0, orig_h)
        b[:, 2] = np.clip((raw_b[:, 2] * det_sz - pad_x) / scale, 0.0, orig_w)
        b[:, 3] = np.clip((raw_b[:, 3] * det_sz - pad_y) / scale, 0.0, orig_h)
        return b

    def extract_cls(raw_b: np.ndarray, sc: np.ndarray, thresh: float, max_k: int, label: str) -> List[Dict[str, Any]]:
        boxes_px = map_boxes(raw_b)
        valid_size = ((boxes_px[:, 2] - boxes_px[:, 0]) >= 8.0) & ((boxes_px[:, 3] - boxes_px[:, 1]) >= 8.0)
        mask = valid_size & (sc >= thresh)
        if not np.any(mask):
            return []
        b_sub = boxes_px[mask]
        s_sub = sc[mask]
        keep = _nms_boxes_np(b_sub, s_sub, iou_thresh=nms_iou, max_keep=max_k)
        results: List[Dict[str, Any]] = []
        for k in keep:
            x1, y1, x2, y2 = [float(v) for v in b_sub[k]]
            results.append({
                "category": label,
                "score": float(s_sub[k]),
                "bbox": (x1, y1, x2, y2),
                "center": (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                "size": (x2 - x1, y2 - y1),
            })
        return results

    if is_decoupled:
        hands = extract_cls(arr[:, 0:4], arr[:, 4], hand_thresh, max_hands, "hand")
        devices = extract_cls(arr[:, 5:9], arr[:, 9], device_thresh, max_devices, "device")
    else:
        hands = extract_cls(arr[:, 0:4], arr[:, 4], hand_thresh, max_hands, "hand")
        devices = extract_cls(arr[:, 0:4], arr[:, 5], device_thresh, max_devices, "device")
    return hands, devices
