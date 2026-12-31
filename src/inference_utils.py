"""Zero-PyTorch, Zero-MediaPipe pure NumPy/OpenCV pre- and post-processing utilities for YOHO v1.0."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

DET_IMG_SIZE: int = 384
POSE_IMG_SIZE: int = 256
INFERENCE_CROP_EXPAND: float = 1.80


def extract_hand_context_crop(
    img_rgb: np.ndarray,
    hand_bbox: Tuple[float, float, float, float],
    out_size: int = POSE_IMG_SIZE,
    expand: float = INFERENCE_CROP_EXPAND,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract a square `expand x` context crop around `hand_bbox=(x1, y1, x2, y2)` with replicate border padding."""
    x1, y1, x2, y2 = hand_bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1, 16.0) * expand

    half = 0.5 * side
    src_pts = np.array(
        [[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[0.0, 0.0], [float(out_size), 0.0], [0.0, float(out_size)]],
        dtype=np.float32,
    )
    M = cv2.getAffineTransform(src_pts, dst_pts)
    crop = cv2.warpAffine(
        img_rgb,
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    meta = {
        "cx": float(cx),
        "cy": float(cy),
        "side": float(side),
        "x0": float(cx - half),
        "y0": float(cy - half),
        "out_size": float(out_size),
    }
    return crop, meta


def map_crop_uv_to_image(uv_norm: np.ndarray, crop_meta: Dict[str, float]) -> np.ndarray:
    """Map `(21, 2)` `[0, 1]` crop keypoints back to full-image pixel coordinates."""
    uv = np.asarray(uv_norm, dtype=np.float32)
    out = np.empty_like(uv)
    out[:, 0] = crop_meta["x0"] + uv[:, 0] * crop_meta["side"]
    out[:, 1] = crop_meta["y0"] + uv[:, 1] * crop_meta["side"]
    return out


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
    """Decode v2.0 `(1, N, 10)` decoupled or legacy v1.0 `(1, N, 6)` ONNX detector output to pixel boxes."""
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
