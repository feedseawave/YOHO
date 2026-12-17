"""Interactive Gradio web app for YOHO (You Only Hold Once) v0.4 — Single & Dual-Hand Grasp Ergonomics Evaluator.

Supports BOTH inference backends & model generations seamlessly:
  - `.onnx` (RECOMMENDED for CPU-only machines — zero PyTorch needed, ~11-15 ms/hand!)
  - `.pt`   (PyTorch checkpoint trained on GPU)
  - Supports both 4-output YOHO v0.4 (with native `hand_presence` rejection) and 3-output v0.3 checkpoints.

Key v0.4 Pipeline Features:
  - Automatic 0 / 1 / 2-Hand Routing:
      * 2 hands detected -> dual-hand isolated crops -> 42-joint X-ray overlay + Left/Right/Combined 0-10 scores
        with bilateral CoM counterbalance!
      * 1 hand detected  -> smart adaptive wide crop on far/off-center shots; full letterbox on close-ups!
      * 0 hands detected -> occlusion-robust YOHO rescue if `hand_presence >= 0.48`, otherwise clean refusal!
  - Optional MediaPipe 3D Sanity-Gated Ensemble & Few-Shot Lab Subjective Calibration.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from .ergonomics import (
    HAND_BONES,
    JOINT_NAMES,
    SUBSCORE_LABELS,
    SUBSCORE_NAMES,
    check_hand_skeleton_sanity,
    combine_dual_hand_ergonomics,
    combine_overall_comfort,
    comfort_level,
    compute_com_balance_score,
    evaluate_hand_ergonomics,
    generate_ergonomic_advice,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

HAND_LANDMARKER_URLS = (
    "https://huggingface.co/feedseawave/YOHO/resolve/main/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
)
DEVICE_DETECTOR_URLS = (
    "https://huggingface.co/feedseawave/YOHO/resolve/main/efficientdet_lite0.tflite",
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
)

DEFAULT_ONNX_REL_PATH = Path("models/yoho_v0_4.onnx")
DEFAULT_ONNX_RELEASE_URLS = (
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_v0_4.onnx",
    "https://github.com/feedseawave/YOHO/releases/download/v0.4.0/yoho_v0_4.onnx",
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_v0_3.onnx",
    "https://github.com/feedseawave/YOHO/releases/download/v0.3.0/yoho_v0_3.onnx",
)


def _download_first_available(dest: Path, urls: Tuple[str, ...]) -> Path:
    """Atomically download an asset from the first reachable mirror."""
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_exc: Optional[Exception] = None
    for url in urls:
        try:
            print(f"[YOHO] Downloading {dest.name} from {url} ...")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.replace(dest)
            print(f"[YOHO] Saved {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MB).")
            return dest
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_exc = exc
            print(f"[YOHO] Mirror failed ({exc}); trying next...")
    raise RuntimeError(f"Failed to download {dest.name} from all mirrors: {last_exc}") from last_exc


def ensure_checkpoint(
    checkpoint_path: str | Path,
    download_urls: Tuple[str, ...] = DEFAULT_ONNX_RELEASE_URLS,
) -> Path:
    """Return local checkpoint path, auto-downloading pretrained YOHO ONNX if absent."""
    path = Path(checkpoint_path)
    if path.exists():
        return path
    # Also check legacy v0.3 local path before downloading if default was requested
    legacy = Path("models/yoho_v0_3.onnx")
    if path == DEFAULT_ONNX_REL_PATH and legacy.exists():
        return legacy
    if path.suffix.lower() == ".onnx" and path.name in ("yoho_v0_4.onnx", "yoho_v0_3.onnx"):
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[YOHO] Checkpoint not found at {path}. Downloading pretrained YOHO ONNX (~35 MB)...")
        tmp_path = path.with_suffix(".onnx.part")
        last_exc: Optional[Exception] = None
        for url in download_urls:
            if path.name not in url:
                continue
            print(f"[YOHO] Trying: {url}")
            try:
                urllib.request.urlretrieve(url, str(tmp_path))
                tmp_path.replace(path)
                print(f"[YOHO] Downloaded pretrained model to {path} ({path.stat().st_size / 1024 / 1024:.2f} MB).")
                return path
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                last_exc = exc
                print(f"[YOHO] Mirror failed ({exc}); trying next source...")
        raise RuntimeError(
            f"Failed to download pretrained YOHO ONNX from all mirrors: {last_exc}\n"
            f"Please download the model manually from GitHub Releases or Hugging Face and place it at {path}."
        ) from last_exc
    raise FileNotFoundError(f"Checkpoint not found: {path}")


class _MediaPipeHandDetector:
    """Multi-hand (up to 2 hands) wrapper for MediaPipe Tasks HandLandmarker (>=0.10.20 / 1.x) & legacy solutions."""

    def __init__(self, task_model_path: Optional[Path] = None, max_hands: int = 2) -> None:
        self.mode: Optional[str] = None
        self.detector = None
        self.mp = None
        self.max_hands = max_hands

        try:
            import mediapipe as mp  # type: ignore

            self.mp = mp
            if hasattr(mp, "tasks"):
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore

                if task_model_path is None:
                    task_model_path = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
                _download_first_available(task_model_path, HAND_LANDMARKER_URLS)

                options = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(task_model_path)),
                    num_hands=max_hands,
                    min_hand_detection_confidence=0.18,
                    min_hand_presence_confidence=0.18,
                )
                self.detector = mp_vision.HandLandmarker.create_from_options(options)
                self.mode = "tasks"
                return

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self.detector = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=max_hands,
                    min_detection_confidence=0.30,
                )
                self.mode = "solutions"
        except Exception as exc:
            print(f"[Warn] MediaPipe hand detector unavailable ({exc}); falling back to ONNX-only.")

    @property
    def available(self) -> bool:
        return self.detector is not None

    def _run_once(self, img_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """Run MediaPipe hand detector once on an RGB array."""
        h, w = img_rgb.shape[:2]
        hands: List[Dict[str, Any]] = []

        if self.mode == "tasks":
            mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
            res = self.detector.detect(mp_img)
            if not res.hand_landmarks:
                return []
            for idx, lms in enumerate(res.hand_landmarks):
                uv = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
                world_xyz = (
                    np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[idx]], dtype=np.float32)
                    if (res.hand_world_landmarks and idx < len(res.hand_world_landmarks))
                    else None
                )
                hand_label, conf = "right", 0.5
                if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
                    cat = res.handedness[idx][0]
                    hand_label = "left" if str(cat.category_name).lower() == "left" else "right"
                    conf = float(cat.score)
                hands.append({"uv": uv, "world_xyz": world_xyz, "anatomical_hand": hand_label, "conf": conf})
        else:
            res = self.detector.process(img_rgb)
            if not res.multi_hand_landmarks:
                return []
            for idx, lm_set in enumerate(res.multi_hand_landmarks):
                uv = np.array([[lm.x * w, lm.y * h] for lm in lm_set.landmark], dtype=np.float32)
                world_xyz = (
                    np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[idx].landmark], dtype=np.float32)
                    if (res.multi_hand_world_landmarks and idx < len(res.multi_hand_world_landmarks))
                    else None
                )
                hand_label, conf = "right", 0.5
                if res.multi_handedness and idx < len(res.multi_handedness):
                    cls = res.multi_handedness[idx].classification[0]
                    hand_label = "left" if cls.label == "Right" else "right"
                    conf = float(cls.score)
                hands.append({"uv": uv, "world_xyz": world_xyz, "anatomical_hand": hand_label, "conf": conf})
        return hands

    def detect_all(self, img_rgb: np.ndarray) -> List[Dict[str, Any]]:
        """Detect up to 2 hands using orig -> 30% BORDER_REPLICATE pad (rescues tight close-ups)."""
        if not self.available:
            return []
        h, w = img_rgb.shape[:2]
        raw = self._run_once(img_rgb)
        if not raw:
            pad = int(round(max(h, w) * 0.30))
            padded = cv2.copyMakeBorder(img_rgb, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE)
            raw_pad = self._run_once(padded)
            for item in raw_pad:
                item["uv"][:, 0] -= pad
                item["uv"][:, 1] -= pad
            raw = raw_pad

        hands: List[Dict[str, Any]] = []
        for item in raw:
            uv = item["uv"]
            xs, ys = uv[:, 0], uv[:, 1]
            span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1.0)
            cx = 0.5 * float(xs.min() + xs.max())
            cy = 0.5 * float(ys.min() + ys.max())
            hands.append({
                **item,
                "span": span,
                "rel_span": span / max(float(h), float(w)),
                "center_px": (cx, cy),
                "center_norm": (cx / max(w, 1), cy / max(h, 1)),
            })

        # Deduplicate overlapping false double-detections of the exact same palm
        if len(hands) == 2:
            c0, c1 = hands[0]["center_px"], hands[1]["center_px"]
            dist = float(np.hypot(c0[0] - c1[0], c0[1] - c1[1]))
            min_span = min(hands[0]["span"], hands[1]["span"])
            if dist < 0.35 * min_span:
                hands = [max(hands, key=lambda d: d["conf"])]

        hands.sort(key=lambda d: d["center_px"][0])
        if len(hands) == 2 and hands[0]["anatomical_hand"] == hands[1]["anatomical_hand"]:
            hands[0]["anatomical_hand"] = "left"
            hands[1]["anatomical_hand"] = "right"
        return hands

    def detect(self, img_rgb: np.ndarray) -> Optional[Dict[str, Any]]:
        hands = self.detect_all(img_rgb)
        return hands[0] if hands else None


class _MediaPipeDeviceDetector:
    """Open-world handheld device detector (EfficientDet-Lite0 int8, 4.6 MB, Apache 2.0)."""

    def __init__(self, model_path: Optional[Path] = None, score_threshold: float = 0.28) -> None:
        self.detector = None
        self.mp = None
        try:
            import mediapipe as mp  # type: ignore

            self.mp = mp
            if hasattr(mp, "tasks"):
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore

                if model_path is None:
                    model_path = Path(__file__).resolve().parents[1] / "models" / "efficientdet_lite0.tflite"
                _download_first_available(model_path, DEVICE_DETECTOR_URLS)
                options = mp_vision.ObjectDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    score_threshold=score_threshold,
                    max_results=5,
                    category_allowlist=["cell phone", "remote"],
                )
                self.detector = mp_vision.ObjectDetector.create_from_options(options)
        except Exception as exc:
            print(f"[Warn] MediaPipe device detector unavailable ({exc}); CoM will use visual ONNX only.")

    @property
    def available(self) -> bool:
        return self.detector is not None

    def detect_devices(self, img_rgb: np.ndarray) -> List[Dict[str, Any]]:
        if not self.available:
            return []
        h, w = img_rgb.shape[:2]
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
        res = self.detector.detect(mp_img)
        if not res.detections:
            return []
        out: List[Dict[str, Any]] = []
        for det in res.detections:
            bb = det.bounding_box
            x1 = max(0, int(bb.origin_x))
            y1 = max(0, int(bb.origin_y))
            x2 = min(w, int(bb.origin_x + bb.width))
            y2 = min(h, int(bb.origin_y + bb.height))
            if x2 - x1 < 18 or y2 - y1 < 18:
                continue
            cat = det.categories[0]
            out.append({
                "box": (x1, y1, x2, y2),
                "score": float(cat.score),
                "label": str(cat.category_name),
            })
        out.sort(key=lambda d: d["score"], reverse=True)
        return out


def _match_device_and_physical_com(
    uv: np.ndarray,
    hand_span: float,
    devices: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Compute physical 0-10 CoM torque balance from the nearest overlapping detected device box."""
    if not devices:
        return None
    palm_pts = uv[[0, 5, 9, 13, 17]]
    gx, gy = float(np.mean(palm_pts[:, 0])), float(np.mean(palm_pts[:, 1]))

    best_dev: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    for dev in devices:
        x1, y1, x2, y2 = dev["box"]
        dw, dh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        # Distance from palm center to box (0 when inside box)
        dx_out = max(x1 - gx, 0.0, gx - x2)
        dy_out = max(y1 - gy, 0.0, gy - y2)
        d_box = float(np.hypot(dx_out, dy_out))
        if d_box <= 0.48 * max(dw, dh) and d_box < best_dist:
            best_dist = d_box
            best_dev = dev

    if best_dev is None:
        return None

    x1, y1, x2, y2 = best_dev["box"]
    dw, dh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    if dw > dh * 1.15:
        lat_oh = abs(pcx - gx) / dw
        vert_oh = (gy - pcy) / dh
        if lat_oh >= abs(vert_oh) * 0.72:
            # Side-cantilever landscape hold (e.g. holding right edge of horizontal phone)
            phys_com = compute_com_balance_score(lat_oh, width_ratio=1.0, is_landscape=True)
            overhang = lat_oh
        else:
            # Bottom-tray landscape hold
            width_r = float(np.clip(max(1.08, (dw / max(hand_span, 1.0)) * 0.65), 0.85, 1.55))
            phys_com = compute_com_balance_score(vert_oh * 0.85, width_ratio=width_r, is_landscape=False)
            overhang = vert_oh
    else:
        vert_oh = (gy - pcy) / dh
        width_r = float(np.clip((dw / max(hand_span, 1.0)) * 0.78, 0.70, 1.35))
        phys_com = compute_com_balance_score(vert_oh, width_ratio=width_r, is_landscape=False)
        overhang = vert_oh

    return {
        "device": best_dev,
        "phys_com": float(phys_com),
        "device_center": (pcx, pcy),
        "palm_center": (gx, gy),
        "overhang": float(overhang),
    }


def _strain_to_rgb(strain: float) -> Tuple[int, int, int]:
    """Map joint strain in [0, 1] to green -> yellow -> red RGB color."""
    s = float(np.clip(strain, 0.0, 1.0))
    if s < 0.5:
        t = s / 0.5
        r = int(34 + t * (234 - 34))
        g = int(197 + t * (179 - 197))
        b = int(94 + t * (8 - 94))
    else:
        t = (s - 0.5) / 0.5
        r = int(234 + t * (220 - 234))
        g = int(179 + t * (38 - 179))
        b = int(8 + t * (38 - 8))
    return (r, g, b)


def _pad_to_square_rgb(img_rgb: np.ndarray) -> Tuple[np.ndarray, int, int, int]:
    """Pad an HxW RGB image to a centered square (side x side) without aspect distortion."""
    h, w = img_rgb.shape[:2]
    side = max(h, w)
    if h == w:
        return img_rgb, 0, 0, side
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left
    sq = cv2.copyMakeBorder(
        img_rgb, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_REPLICATE
    )
    return sq, pad_left, pad_top, side


def _preprocess_crop_numpy(crop_rgb: np.ndarray, img_size: int) -> Tuple[np.ndarray, int, int, int]:
    """Aspect-preserving square letterbox + ImageNet normalization -> (1, 3, img_size, img_size)."""
    sq, pad_l, pad_t, side = _pad_to_square_rgb(crop_rgb)
    resized = cv2.resize(sq, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(normed, axis=0).astype(np.float32), pad_l, pad_t, side


def _compute_hand_crop_box(
    hand: Dict[str, Any],
    img_w: int,
    img_h: int,
    other_hand: Optional[Dict[str, Any]] = None,
    expand_factor: float = 2.7,
) -> Tuple[int, int, int, int]:
    """Compute a device-preserving square ROI box around a detected hand.

    When a second hand is present (dual-hand mode), gently isolates each hand's side of the device
    so neither crop swallows the opposite palm.
    """
    cx, cy = hand["center_px"]
    span = hand["span"]
    uv = hand["uv"]

    # Shift slightly along wrist -> middle-MCP direction to keep phone body & overhang inside ROI
    dir_vec = uv[9] - uv[0]
    dir_norm = float(np.linalg.norm(dir_vec)) + 1e-6
    shift_px = (dir_vec / dir_norm) * (0.22 * span)
    cx_s = cx + float(shift_px[0])
    cy_s = cy + float(shift_px[1])

    if other_hand is not None:
        side = max(span * 2.35, min(img_w, img_h) * 0.34)
        ox, _ = other_hand["center_px"]
        mid_x = 0.5 * (cx + ox)
        half = side * 0.5
        if cx < ox:
            x1 = int(max(0, round(cx_s - half)))
            x2 = int(min(img_w, max(round(cx + 0.68 * span), round(mid_x + 0.12 * span))))
            x2 = min(img_w, max(x2, x1 + int(span * 1.4)))
        else:
            x2 = int(min(img_w, round(cx_s + half)))
            x1 = int(max(0, min(round(cx - 0.68 * span), round(mid_x - 0.12 * span))))
            x1 = max(0, min(x1, x2 - int(span * 1.4)))
        y1 = int(max(0, round(cy_s - half)))
        y2 = int(min(img_h, round(cy_s + half)))
    else:
        side = max(span * expand_factor, min(img_w, img_h) * 0.44)
        half = side * 0.5
        x1 = int(max(0, round(cx_s - half)))
        y1 = int(max(0, round(cy_s - half)))
        x2 = int(min(img_w, round(cx_s + half)))
        y2 = int(min(img_h, round(cy_s + half)))

    if x2 - x1 < 24 or y2 - y1 < 24:
        return (0, 0, img_w, img_h)
    return (x1, y1, x2, y2)


class GraspErgonomicsPredictor:
    """Dual-backend (.onnx zero-PyTorch CPU or .pt) + Multi-Hand (0/1/2) Router & Presence Gate."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibrator_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        presence_threshold: float = 0.48,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.backend = "onnx" if self.checkpoint_path.suffix.lower() == ".onnx" else "torch"
        self.img_size = 224
        self.ort_session = None
        self.model = None
        self.device = None
        self.num_scores = 6
        self.has_presence_head = False
        self.presence_threshold = presence_threshold

        if self.backend == "onnx":
            import onnxruntime as ort  # type: ignore

            self.ort_session = ort.InferenceSession(
                str(self.checkpoint_path),
                providers=["CPUExecutionProvider"],
            )
            in_shape = self.ort_session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int):
                self.img_size = int(in_shape[2])
            outs = self.ort_session.get_outputs()
            if len(outs) >= 1 and len(outs[0].shape) == 2 and isinstance(outs[0].shape[1], int):
                self.num_scores = int(outs[0].shape[1])
            self.has_presence_head = len(outs) >= 4
        else:
            import torch
            from .model import DEFAULT_BACKBONE, GraspErgonomicsNet

            self.device = torch.device(
                device if device else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            backbone_name = ckpt.get("backbone_name", DEFAULT_BACKBONE)
            head_dim = int(ckpt.get("head_dim", 128))
            self.num_scores = int(ckpt.get("num_scores", 6))
            self.img_size = int(ckpt.get("img_size", 224))

            self.model = GraspErgonomicsNet(
                backbone_name=backbone_name,
                pretrained=False,
                head_dim=head_dim,
                num_scores=self.num_scores,
            )
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.has_presence_head = True

        self.calibrator: Optional[Dict[str, Any]] = None
        if calibrator_path and Path(calibrator_path).exists():
            with open(calibrator_path, "r", encoding="utf-8") as f:
                self.calibrator = json.load(f)

        self.mp_hands = _MediaPipeHandDetector(max_hands=2)
        self.device_detector = _MediaPipeDeviceDetector(score_threshold=0.28)

    def _forward_numpy(
        self, input_nchw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self.backend == "onnx":
            assert self.ort_session is not None
            in_name = self.ort_session.get_inputs()[0].name
            outs = self.ort_session.run(None, {in_name: input_nchw})
            scores, joint_strain, joints_2d = outs[0][0], outs[1][0], outs[2][0]
            presence = float(outs[3][0].reshape(-1)[0]) if len(outs) >= 4 else 1.0
            return scores, joint_strain, joints_2d, presence

        import torch

        assert self.model is not None and self.device is not None
        with torch.no_grad():
            tensor = torch.from_numpy(input_nchw).to(self.device)
            out = self.model(tensor)
            presence = float(out["hand_presence"][0].reshape(-1)[0].item()) if "hand_presence" in out else 1.0
            return (
                out["scores"][0].float().cpu().numpy(),
                out["joint_strain"][0].float().cpu().numpy(),
                out["joints_2d"][0].float().cpu().numpy(),
                presence,
            )

    def _evaluate_single_roi(
        self,
        img_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        mp_hand: Optional[Dict[str, Any]],
        force_flip: bool,
        mode: str,
        visual_weight: float,
    ) -> Dict[str, Any]:
        x1, y1, x2, y2 = box
        crop = img_rgb[y1:y2, x1:x2]
        was_flipped = bool(force_flip)
        anatomical_hand = mp_hand["anatomical_hand"] if mp_hand is not None else "right"
        if was_flipped:
            crop = np.ascontiguousarray(crop[:, ::-1, :])
            anatomical_hand = "left" if anatomical_hand == "right" else "right"

        input_nchw, pad_l, pad_t, sq_side = _preprocess_crop_numpy(crop, self.img_size)
        scores_vis, strain_vis, joints_2d_crop, presence = self._forward_numpy(input_nchw)

        uv_vis = np.zeros_like(joints_2d_crop)
        if was_flipped:
            cw = max(1, x2 - x1)
            crop_x = joints_2d_crop[:, 0] * sq_side - pad_l
            uv_vis[:, 0] = x1 + (cw - crop_x)
        else:
            uv_vis[:, 0] = x1 + joints_2d_crop[:, 0] * sq_side - pad_l
        uv_vis[:, 1] = y1 + joints_2d_crop[:, 1] * sq_side - pad_t

        if len(scores_vis) == 5:
            scores_vis = np.append(scores_vis, np.float32(8.5))

        # Optional MediaPipe 3D sanity-gated branch
        scores_geo: Optional[np.ndarray] = None
        strain_geo: Optional[np.ndarray] = None
        mp_sanity_note = ""
        if mp_hand is not None and mp_hand.get("world_xyz") is not None:
            is_sane, reason = check_hand_skeleton_sanity(mp_hand["world_xyz"], handedness=anatomical_hand)
            if is_sane:
                vis_com = float(scores_vis[5]) if self.num_scores >= 6 else None
                ev_geo = evaluate_hand_ergonomics(
                    mp_hand["world_xyz"],
                    handedness=anatomical_hand,
                    com_balance=vis_com,
                )
                scores_geo = ev_geo.as_score_vector()
                strain_geo = ev_geo.joint_strain
            else:
                mp_sanity_note = f" (rejected distorted MediaPipe 3D: {reason})"

        used_mode = "visual_only (YOHO ONNX)"
        disagreement = 0.0
        if mode == "geo_only" and scores_geo is not None and strain_geo is not None:
            scores_final = scores_geo.copy()
            strain_final = strain_geo.copy()
            uv_draw = mp_hand["uv"] if mp_hand is not None else uv_vis
            used_mode = "geo_only"
        elif mode == "ensemble" and scores_geo is not None and strain_geo is not None:
            mp_conf = float(mp_hand.get("conf", 0.8)) if mp_hand is not None else 0.8
            conf_factor = float(np.clip((mp_conf - 0.5) / 0.5, 0.2, 1.0)) if mp_conf > 0 else 0.8
            w_geo = (1.0 - float(np.clip(visual_weight, 0.0, 1.0))) * conf_factor
            w_vis = 1.0 - w_geo
            scores_final = w_vis * scores_vis + w_geo * scores_geo
            scores_final[5] = scores_vis[5]
            scores_final[0] = combine_overall_comfort(
                float(scores_final[1]), float(scores_final[2]),
                float(scores_final[3]), float(scores_final[4]),
                com_balance=float(scores_final[5]),
            )
            strain_final = w_vis * strain_vis + w_geo * strain_geo
            uv_draw = mp_hand["uv"] if mp_hand is not None else uv_vis
            used_mode = f"ensemble (visual {w_vis:.0%} + skeleton {w_geo:.0%})"
            disagreement = float(abs(scores_vis[0] - scores_geo[0]))
        else:
            scores_final = scores_vis.copy()
            strain_final = strain_vis.copy()
            uv_draw = mp_hand["uv"] if mp_hand is not None else uv_vis

        # Optional lab subjective calibration
        calibrated_overall = float(scores_final[0])
        is_calibrated = False
        if self.calibrator is not None:
            feat_vec = np.concatenate([scores_vis, strain_vis], axis=0)
            coef = np.asarray(self.calibrator["coef"], dtype=np.float64)
            if len(coef) == len(feat_vec):
                intercept = float(self.calibrator["intercept"])
                calibrated_overall = float(np.clip(np.dot(feat_vec, coef) + intercept, 0.0, 10.0))
                is_calibrated = True

        scores_dict = {
            "overall": round(calibrated_overall, 1),
            "thumb": round(float(scores_final[1]), 1),
            "finger_posture": round(float(scores_final[2]), 1),
            "splay_synergy": round(float(scores_final[3]), 1),
            "grip_arch": round(float(scores_final[4]), 1),
            "com_balance": round(float(scores_final[5]), 1),
        }
        top3_idx = np.argsort(strain_final)[::-1][:3]
        top3_joints = [(JOINT_NAMES[int(i)], round(float(strain_final[int(i)]), 2)) for i in top3_idx]

        return {
            "box": box,
            "anatomical_hand": anatomical_hand,
            "scores": scores_dict,
            "scores_raw": scores_vis,
            "scores_geo": scores_geo,
            "joint_strain": strain_final,
            "joints_2d_orig": uv_draw,
            "hand_presence": round(presence, 3),
            "used_mode": used_mode,
            "disagreement": round(disagreement, 2),
            "is_calibrated": is_calibrated,
            "top3_strain_joints": top3_joints,
            "mp_sanity_note": mp_sanity_note,
            "mp_rel_span": float(mp_hand["rel_span"]) if mp_hand is not None else 0.5,
        }

    def predict(
        self,
        image: Image.Image,
        auto_crop: bool = True,
        force_flip: bool = False,
        mode: str = "ensemble",
        visual_weight: float = 0.70,
        dual_hand: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate 0, 1, or 2 hands via the honest 3-stage hybrid pipeline:
          1) MediaPipe HandLandmarker (orig -> pad30) for pixel-accurate 2D 21/42-joint landmarks
          2) EfficientDet-Lite0 for open-world device detection (physical CoM + refusal gate)
          3) YOHO v0.4 ONNX for 0-10 comfort, joint strain, visual CoM & device-gated occlusion rescue
        """
        t0 = time.perf_counter()
        img_rgb = np.array(image.convert("RGB"))
        if force_flip:
            img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
        h, w = img_rgb.shape[:2]

        mp_hands_list = self.mp_hands.detect_all(img_rgb) if self.mp_hands.available else []
        devices = self.device_detector.detect_devices(img_rgb) if self.device_detector.available else []

        hand_results: List[Dict[str, Any]] = []
        status_notes: List[str] = []
        com_overlay: Optional[Dict[str, Any]] = None
        skeleton_visible = True

        if dual_hand and len(mp_hands_list) >= 2:
            # DUAL-HAND MODE: isolate Left & Right hands cleanly -> 42-joint X-ray + bilateral CoM
            h0, h1 = mp_hands_list[0], mp_hands_list[1]
            for cur, oth in [(h0, h1), (h1, h0)]:
                box = _compute_hand_crop_box(cur, w, h, other_hand=oth)
                r_single = self._evaluate_single_roi(img_rgb, box, cur, False, mode, visual_weight)
                hand_results.append(r_single)
            status_notes.append(
                f"Dual-hand grasp ({hand_results[0]['anatomical_hand']} + {hand_results[1]['anatomical_hand']}, 42 joints, MediaPipe 2D + YOHO)"
            )
            if devices:
                com_overlay = {"device": devices[0], "draw_lever": False}
        elif len(mp_hands_list) >= 1:
            # SINGLE-HAND DETECTED: pixel-accurate MediaPipe 2D + YOHO/ensemble ergonomics + physical CoM
            mh = mp_hands_list[0]
            cx_n, cy_n = mh["center_norm"]
            offset = max(abs(cx_n - 0.5), abs(cy_n - 0.5))
            rel_span = mh["rel_span"]
            if auto_crop and (rel_span < 0.34 or offset > 0.22):
                box = _compute_hand_crop_box(mh, w, h, other_hand=None, expand_factor=2.75)
                crop_reason = f"Smart wide crop ({mh['anatomical_hand']} hand, span {rel_span:.0%})"
            else:
                box = (0, 0, w, h)
                crop_reason = f"Single-hand ({mh['anatomical_hand']} hand, conf {mh['conf']:.2f})"
            r_single = self._evaluate_single_roi(img_rgb, box, mh, False, mode, visual_weight)

            # Ground CoM torque balance in exact detected device geometry when available
            phys = _match_device_and_physical_com(mh["uv"], mh["span"], devices)
            if phys is not None:
                vis_com = float(r_single["scores"]["com_balance"])
                blended_com = round(float(np.clip(0.65 * phys["phys_com"] + 0.35 * vis_com, 0.0, 10.0)), 1)
                sc = r_single["scores"]
                sc["com_balance"] = blended_com
                if not r_single["is_calibrated"]:
                    sc["overall"] = round(
                        combine_overall_comfort(
                            sc["thumb"], sc["finger_posture"], sc["splay_synergy"], sc["grip_arch"],
                            com_balance=blended_com,
                        ),
                        1,
                    )
                com_overlay = {**phys, "draw_lever": True}
                status_notes.append(
                    f"{crop_reason} | Device CoM grounded ({phys['device']['label']} {phys['device']['score']:.2f})"
                )
            else:
                status_notes.append(f"{crop_reason} | Visual CoM (no phone box detected)")
            if r_single["mp_sanity_note"]:
                status_notes.append(r_single["mp_sanity_note"].strip())
            if rel_span < 0.14:
                status_notes.append("Hand is small/far — move closer for higher precision")
            hand_results.append(r_single)
        elif devices:
            # 0 HANDS, 1+ DEVICE: device-gated occluded grasp rescue (NEVER draws a guessed skeleton!)
            dev = devices[0]
            dx1, dy1, dx2, dy2 = dev["box"]
            dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
            side = max(float(dx2 - dx1), float(dy2 - dy1)) * 1.65
            rx1 = max(0, int(round(dcx - side * 0.5)))
            ry1 = max(0, int(round(dcy - side * 0.5)))
            rx2 = min(w, int(round(dcx + side * 0.5)))
            ry2 = min(h, int(round(dcy + side * 0.5)))
            box = (rx1, ry1, rx2, ry2) if (rx2 - rx1 >= 32 and ry2 - ry1 >= 32) else (0, 0, w, h)
            r_occ = self._evaluate_single_roi(img_rgb, box, None, False, "visual_only", 1.0)
            com_overlay = {"device": dev, "draw_lever": False, "occluded": True}
            if (not self.has_presence_head) or r_occ["hand_presence"] >= 0.78:
                skeleton_visible = False
                hand_results.append(r_occ)
                status_notes.append(
                    f"Occluded grasp estimate ({dev['label']} detected, hand_presence={r_occ['hand_presence']:.2f}) — "
                    "2D skeleton hidden because hand landmarks are heavily occluded"
                )
            else:
                status_notes.append(
                    f"Standalone {dev['label']} detected without a visible supporting hand "
                    f"(hand_presence={r_occ['hand_presence']:.2f} < 0.78)."
                )
        else:
            # 0 HANDS & 0 DEVICES: ironclad hard refusal (zero hallucination on non-hand scenes!)
            status_notes.append(
                "No hand or handheld device detected. Please upload a photo of one or both hands holding a device."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # Clean Refusal Output (NO hallucinated skeleton!)
        if not hand_results:
            canvas_ref = self.render_device_com(img_rgb, com_overlay) if com_overlay is not None else img_rgb
            return {
                "valid_grasp": False,
                "num_hands": 0,
                "skeleton_visible": False,
                "hand_presence": 0.0,
                "scores": {k: 0.0 for k in SUBSCORE_NAMES},
                "scores_raw": np.zeros(6, dtype=np.float32),
                "scores_geo": None,
                "joint_strain": np.zeros(21, dtype=np.float32),
                "joints_2d_orig": np.zeros((21, 2), dtype=np.float32),
                "hands": [],
                "overlay_image": Image.fromarray(canvas_ref),
                "detect_status": " | ".join(status_notes),
                "used_mode": "rejected (no valid grasp)",
                "disagreement": 0.0,
                "is_calibrated": False,
                "top3_strain_joints": [],
                "elapsed_ms": elapsed_ms,
            }

        # Render device CoM overlay + 1-hand (21 joints) or 2-hand (42 joints) skeleton (suppressed if occluded)
        canvas = img_rgb.copy()
        if com_overlay is not None:
            canvas = self.render_device_com(canvas, com_overlay)
        if skeleton_visible:
            for hr in hand_results:
                tag = f"{hr['anatomical_hand'].upper()} {hr['scores']['overall']:.1f}" if len(hand_results) == 2 else None
                draw_box = hr["box"] if (len(hand_results) == 2) else (0, 0, w, h)
                canvas = self.render_overlay(canvas, draw_box, hr["joints_2d_orig"], hr["joint_strain"], label=tag)

        if len(hand_results) == 1:
            hr = hand_results[0]
            return {
                "valid_grasp": True,
                "num_hands": 1,
                "skeleton_visible": skeleton_visible,
                "hand_presence": hr["hand_presence"],
                "scores": hr["scores"],
                "scores_raw": hr["scores_raw"],
                "scores_geo": hr["scores_geo"],
                "joint_strain": hr["joint_strain"],
                "joints_2d_orig": hr["joints_2d_orig"],
                "hands": hand_results,
                "overlay_image": Image.fromarray(canvas),
                "detect_status": " | ".join(status_notes),
                "used_mode": hr["used_mode"],
                "disagreement": hr["disagreement"],
                "is_calibrated": hr["is_calibrated"],
                "top3_strain_joints": hr["top3_strain_joints"],
                "elapsed_ms": elapsed_ms,
            }

        # Dual-hand combined summary
        palm_centers = [
            (float(hr["joints_2d_orig"][9, 0]) / max(w, 1), float(hr["joints_2d_orig"][9, 1]) / max(h, 1))
            for hr in hand_results
        ]
        merged_scores = combine_dual_hand_ergonomics([hr["scores"] for hr in hand_results], palm_centers)
        merged_raw = np.mean([hr["scores_raw"] for hr in hand_results], axis=0)
        merged_raw[5] = merged_scores["com_balance"]
        merged_raw[0] = merged_scores["overall"]

        # Merge top-3 strained joints across both hands with L/R prefix
        all_joint_strains: List[Tuple[str, float]] = []
        for hr in hand_results:
            prefix = "L:" if hr["anatomical_hand"] == "left" else "R:"
            for j_idx in range(21):
                all_joint_strains.append((f"{prefix}{JOINT_NAMES[j_idx]}", round(float(hr["joint_strain"][j_idx]), 2)))
        all_joint_strains.sort(key=lambda x: x[1], reverse=True)

        return {
            "valid_grasp": True,
            "num_hands": 2,
            "skeleton_visible": True,
            "hand_presence": round(float(min(hr["hand_presence"] for hr in hand_results)), 3),
            "scores": merged_scores,
            "scores_raw": merged_raw,
            "scores_geo": None,
            "joint_strain": np.maximum(hand_results[0]["joint_strain"], hand_results[1]["joint_strain"]),
            "joints_2d_orig": hand_results[0]["joints_2d_orig"],
            "hands": hand_results,
            "overlay_image": Image.fromarray(canvas),
            "detect_status": " | ".join(status_notes),
            "used_mode": f"dual_hand ({hand_results[0]['used_mode']})",
            "disagreement": max(hr["disagreement"] for hr in hand_results),
            "is_calibrated": any(hr["is_calibrated"] for hr in hand_results),
            "top3_strain_joints": all_joint_strains[:3],
            "elapsed_ms": elapsed_ms,
        }

    @staticmethod
    def render_device_com(img_rgb: np.ndarray, com_overlay: Dict[str, Any]) -> np.ndarray:
        """Draw subtle detected device outline and (in single-hand mode) physical CoM lever arm."""
        canvas = img_rgb.copy()
        h, w = canvas.shape[:2]
        scale = max(1.0, min(h, w) / 480.0)
        dx1, dy1, dx2, dy2 = com_overlay["device"]["box"]
        cyan = (56, 189, 248)
        thick = max(1, int(1.8 * scale))
        # Dashed rectangle around detected device
        dash = max(8, int(10 * scale))
        for x in range(dx1, dx2, dash * 2):
            cv2.line(canvas, (x, dy1), (min(dx2, x + dash), dy1), cyan, thick, cv2.LINE_AA)
            cv2.line(canvas, (x, dy2), (min(dx2, x + dash), dy2), cyan, thick, cv2.LINE_AA)
        for y in range(dy1, dy2, dash * 2):
            cv2.line(canvas, (dx1, y), (dx1, min(dy2, y + dash)), cyan, thick, cv2.LINE_AA)
            cv2.line(canvas, (dx2, y), (dx2, min(dy2, y + dash)), cyan, thick, cv2.LINE_AA)

        if com_overlay.get("draw_lever") and "device_center" in com_overlay and "palm_center" in com_overlay:
            pcx, pcy = int(round(com_overlay["device_center"][0])), int(round(com_overlay["device_center"][1]))
            gx, gy = int(round(com_overlay["palm_center"][0])), int(round(com_overlay["palm_center"][1]))
            cv2.line(canvas, (gx, gy), (pcx, pcy), cyan, max(2, int(2.2 * scale)), cv2.LINE_AA)
            r = max(6, int(8 * scale))
            cv2.circle(canvas, (pcx, pcy), r, (15, 23, 42), -1, cv2.LINE_AA)
            cv2.circle(canvas, (pcx, pcy), r, cyan, max(2, int(2 * scale)), cv2.LINE_AA)
            cv2.line(canvas, (pcx - r, pcy), (pcx + r, pcy), cyan, max(1, int(1.6 * scale)), cv2.LINE_AA)
            cv2.line(canvas, (pcx, pcy - r), (pcx, pcy + r), cyan, max(1, int(1.6 * scale)), cv2.LINE_AA)
            font_sc = 0.42 * scale
            cv2.putText(canvas, "CoM", (pcx + r + 4, pcy + int(4 * scale)), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (15, 23, 42), max(3, int(3 * scale)), cv2.LINE_AA)
            cv2.putText(canvas, "CoM", (pcx + r + 4, pcy + int(4 * scale)), cv2.FONT_HERSHEY_SIMPLEX, font_sc, cyan, max(1, int(1.4 * scale)), cv2.LINE_AA)
        if com_overlay.get("occluded"):
            lbl = "DEVICE · OCCLUDED GRASP"
            font_sc = 0.44 * scale
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
            tx, ty = dx1 + 4, max(th + 8, dy1 - 6)
            cv2.rectangle(canvas, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (15, 23, 42), -1)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_sc, cyan, max(1, int(1.3 * scale)), cv2.LINE_AA)
        return canvas

    @staticmethod
    def render_overlay(
        img_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        uv_orig: np.ndarray,
        joint_strain: np.ndarray,
        label: Optional[str] = None,
    ) -> np.ndarray:
        canvas = img_rgb.copy()
        h, w = canvas.shape[:2]
        scale = max(1.0, min(h, w) / 480.0)
        x1, y1, x2, y2 = box

        if (x2 - x1) < w - 4 or (y2 - y1) < h - 4:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 220, 255), max(1, int(1.5 * scale)))
            if label:
                font_sc = 0.55 * scale
                thick = max(2, int(2 * scale))
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, thick)
                tx, ty = x1 + 6, max(th + 8, y1 + int(22 * scale))
                cv2.rectangle(canvas, (tx - 4, ty - th - 5), (tx + tw + 6, ty + 5), (15, 23, 42), -1)
                cv2.putText(
                    canvas, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, font_sc, (255, 255, 255), thick, cv2.LINE_AA,
                )

        for a, b in HAND_BONES:
            pt_a = (int(round(uv_orig[a, 0])), int(round(uv_orig[a, 1])))
            pt_b = (int(round(uv_orig[b, 0])), int(round(uv_orig[b, 1])))
            bone_color = _strain_to_rgb(0.5 * (joint_strain[a] + joint_strain[b]))
            cv2.line(canvas, pt_a, pt_b, bone_color, max(2, int(2.5 * scale)), cv2.LINE_AA)

        for idx in range(21):
            pt = (int(round(uv_orig[idx, 0])), int(round(uv_orig[idx, 1])))
            s = float(joint_strain[idx])
            color = _strain_to_rgb(s)
            radius = max(3, int((4.0 + 5.0 * s) * scale))
            cv2.circle(canvas, pt, radius + max(1, int(scale)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, radius, color, -1, cv2.LINE_AA)

        return canvas


MODE_CHOICES = [
    ("Hybrid Ensemble (YOHO ONNX + Sanity-Gated MediaPipe 3D + Physical CoM, Recommended)", "ensemble"),
    ("Visual YOHO ONNX Only (Occlusion-Robust + Physical CoM)", "visual_only"),
    ("MediaPipe 3D Skeleton Formula Only (Reference Baseline)", "geo_only"),
]


def build_gradio_demo(predictor: GraspErgonomicsPredictor) -> gr.Blocks:
    def run_single(
        image: Optional[Image.Image],
        auto_crop: bool,
        dual_hand: bool,
        force_flip: bool,
        mode: str,
        vis_weight: float,
    ):
        if image is None:
            return None, "Please upload a photo of one or both hands holding a smartphone or handheld device.", None

        res = predictor.predict(
            image,
            auto_crop=auto_crop,
            force_flip=force_flip,
            mode=mode,
            visual_weight=vis_weight,
            dual_hand=dual_hand,
        )
        if not res["valid_grasp"]:
            refusal_md = (
                "### No Valid Handheld Grasp Detected\n"
                f"**Status:** {res['detect_status']}  \n"
                f"**Latency:** {res['elapsed_ms']:.1f} ms\n\n"
                "Tip: Frame one or both hands holding the device clearly and close enough to fill ~40–80% of the view."
            )
            return res["overlay_image"], refusal_md, pd.DataFrame()

        s = res["scores"]
        level_text, level_color = comfort_level(s["overall"])
        advice_list = generate_ergonomic_advice(s)

        cal_tag = "(Lab Subjective Calibration Active)" if res["is_calibrated"] else "(Biomechanical Baseline)"
        top_strain_str = ", ".join([f"`{name}` ({val:.2f})" for name, val in res["top3_strain_joints"]])
        advice_md = "\n".join([f"- {line}" for line in advice_list])

        disagree_md = ""
        if res["disagreement"] > 1.8:
            disagree_md = (
                f"\n> **Branch Disagreement Notice**: Visual ONNX and MediaPipe 3D scores differ by **{res['disagreement']:.1f} pts**.\n"
            )

        hand_breakdown = ""
        if res["num_hands"] == 2:
            h0, h1 = res["hands"][0], res["hands"][1]
            hand_breakdown = (
                f"**Bilateral Breakdown:** {h0['anatomical_hand'].title()} Hand **{h0['scores']['overall']:.1f}/10** | "
                f"{h1['anatomical_hand'].title()} Hand **{h1['scores']['overall']:.1f}/10**  \n"
            )

        occ_note = ""
        if not res.get("skeleton_visible", True):
            occ_note = (
                "\n> **Heavy Occlusion Notice**: A handheld device was detected, but the supporting hand is too occluded for reliable 2D landmarks. "
                "The skeleton overlay is intentionally suppressed; the score below is a visual-only estimate.\n"
            )
        summary_md = f"""
### Overall Grasp Comfort: <span style="color:{level_color}; font-size:1.5em;">**{s['overall']:.1f} / 10.0**</span>
**Rating Level:** {level_text} {cal_tag}  
{hand_breakdown}**Hands Evaluated:** `{res['num_hands']}` | **Presence Confidence:** `{res['hand_presence']:.2f}` | **Mode:** `{res['used_mode']}` | **Latency:** **{res['elapsed_ms']:.1f} ms**  
**Detection Status:** {res['detect_status']}
{occ_note}{disagree_md}
---
#### Top Strained / Deviated Joints (Green = Relaxed, Yellow = Moderate, Red = High Load)
{top_strain_str}

#### Ergonomic Observations & Recommendations
{advice_md}
"""
        vis_arr = res["scores_raw"]
        geo_arr = res["scores_geo"]
        rows = []
        for idx, key in enumerate(SUBSCORE_NAMES):
            row: Dict[str, Any] = {
                "Ergonomic Dimension": SUBSCORE_LABELS[key],
                "Final Score (0-10)": s[key],
            }
            if res["num_hands"] == 2:
                h0, h1 = res["hands"][0], res["hands"][1]
                row[f"{h0['anatomical_hand'].title()} Hand"] = h0["scores"][key]
                row[f"{h1['anatomical_hand'].title()} Hand"] = h1["scores"][key]
            else:
                row["Visual ONNX Branch"] = round(float(vis_arr[idx]), 1)
                row["MediaPipe 3D Branch"] = round(float(geo_arr[idx]), 1) if geo_arr is not None else "Not Detected"
            rows.append(row)
        table_df = pd.DataFrame(rows)
        return res["overlay_image"], summary_md, table_df

    def run_batch(
        files: Optional[List[Any]],
        auto_crop: bool,
        dual_hand: bool,
        force_flip: bool,
        mode: str,
        vis_weight: float,
    ):
        if not files:
            return pd.DataFrame(), None

        rows = []
        for f in files:
            path = Path(f.name if hasattr(f, "name") else str(f))
            try:
                img = Image.open(path).convert("RGB")
                res = predictor.predict(
                    img, auto_crop=auto_crop, force_flip=force_flip, mode=mode,
                    visual_weight=vis_weight, dual_hand=dual_hand,
                )
                if not res["valid_grasp"]:
                    rows.append({
                        "filename": path.name,
                        "num_hands": 0,
                        "hand_presence": res["hand_presence"],
                        "rating_level": "Rejected (No valid grasp)",
                    })
                    continue
                s = res["scores"]
                level_text, _ = comfort_level(s["overall"])
                rows.append({
                    "filename": path.name,
                    "num_hands": res["num_hands"],
                    "hand_presence": res["hand_presence"],
                    "overall_0_10": s["overall"],
                    "rating_level": level_text,
                    "thumb_0_10": s["thumb"],
                    "finger_posture_0_10": s["finger_posture"],
                    "splay_synergy_0_10": s["splay_synergy"],
                    "grip_arch_0_10": s["grip_arch"],
                    "com_balance_0_10": s["com_balance"],
                    "top_strain_joint": res["top3_strain_joints"][0][0] if res["top3_strain_joints"] else "",
                })
            except Exception as exc:
                rows.append({"filename": path.name, "rating_level": f"Failed to read: {exc}"})

        df = pd.DataFrame(rows)
        tmp_csv = Path(tempfile.gettempdir()) / "yoho_batch_results.csv"
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        return df, str(tmp_csv)

    with gr.Blocks(title="YOHO v0.4 — Grasp Ergonomics Evaluator (0-10)") as demo:
        gr.Markdown(
            """
            # YOHO (You Only Hold Once) v0.4 — Single & Dual-Hand Grasp Ergonomics Evaluator (0–10)
            Upload a photo of **one or both hands** holding a smartphone, controller, mouse, or handheld tool to evaluate **0–10 ergonomic comfort**, inspect **5 interpretable biomechanical dimensions** (including **Center-of-Mass tipping torque**), and visualize **21- or 42-joint strain X-ray overlays** with automatic non-hand refusal.
            """
        )

        with gr.Tab("Single / Dual-Hand Diagnosis"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", label="Upload Grasp Photo (Single or Two-Hand, Wide or Close-Up)")
                    in_mode = gr.Radio(choices=MODE_CHOICES, value="ensemble", label="Evaluation Mode")
                    in_weight = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.70, step=0.05,
                        label="Visual ONNX Weight in Ensemble Mode",
                    )
                    chk_crop = gr.Checkbox(
                        value=True,
                        label="Smart Adaptive Framing (auto-crops wide/off-center shots; keeps full frame on close-ups)",
                    )
                    chk_dual = gr.Checkbox(
                        value=True,
                        label="Enable Dual-Hand Evaluation (42-joint Left + Right X-ray & bilateral CoM counterbalance)",
                    )
                    chk_flip = gr.Checkbox(value=False, label="Manual Horizontal Flip (optional for mirrored selfies)")
                    btn_eval = gr.Button("Evaluate Grasp", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="pil", label="21 / 42-Joint Strain X-Ray Overlay (Green -> Yellow -> Red)")
                    out_md = gr.Markdown()
                    out_table = gr.Dataframe(label="Sub-Score Breakdown (0–10)", interactive=False)

            btn_eval.click(
                fn=run_single,
                inputs=[in_img, chk_crop, chk_dual, chk_flip, in_mode, in_weight],
                outputs=[out_img, out_md, out_table],
            )

        with gr.Tab("Batch Evaluation (CSV Export)"):
            gr.Markdown("Upload multiple prototype / participant grasp photos at once to generate a 0–10 comparison table and export CSV.")
            in_files = gr.File(file_count="multiple", file_types=["image"], label="Upload Batch Photos")
            with gr.Row():
                b_mode = gr.Dropdown(choices=MODE_CHOICES, value="ensemble", label="Evaluation Mode")
                b_weight = gr.Slider(0.0, 1.0, value=0.70, step=0.05, label="Visual ONNX Weight")
            with gr.Row():
                b_crop = gr.Checkbox(value=True, label="Smart Adaptive Framing")
                b_dual = gr.Checkbox(value=True, label="Enable Dual-Hand Evaluation")
                b_flip = gr.Checkbox(value=False, label="Flip All Images Horizontally")
            btn_batch = gr.Button("Run Batch Evaluation", variant="primary")
            out_batch_df = gr.Dataframe(label="Batch Results", interactive=False)
            out_csv = gr.File(label="Download CSV (Excel / SPSS / R Ready)")

            btn_batch.click(
                fn=run_batch,
                inputs=[in_files, b_crop, b_dual, b_flip, b_mode, b_weight],
                outputs=[out_batch_df, out_csv],
            )

        with gr.Tab("Download ONNX Model"):
            gr.Markdown(
                f"""
                ### Download Lightweight CPU-Ready Model (Zero PyTorch Required)
                Currently loaded checkpoint: `{predictor.checkpoint_path.name}` (~9.0M params, ~12–15 ms/hand on standard CPU).
                """
            )
            gr.File(value=str(predictor.checkpoint_path), label="Download Model Checkpoint")

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch Gradio UI for YOHO v0.4 0-10 Grasp Ergonomics Evaluation")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_ONNX_REL_PATH),
        help="Path to yoho_v0_4.onnx (or yoho_v0_3.onnx / best_model.pt)",
    )
    p.add_argument("--calibrator", type=str, default=None, help="Optional lab_calibrator.json")
    p.add_argument("--share", action="store_true", help="Create public Gradio link")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ckpt_path = ensure_checkpoint(args.checkpoint)
    predictor = GraspErgonomicsPredictor(ckpt_path, calibrator_path=args.calibrator)
    app = build_gradio_demo(predictor)
    app.launch(server_port=args.port, share=args.share)
