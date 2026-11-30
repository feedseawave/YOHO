"""Interactive Gradio web app for YOHO (You Only Hold Once) — 0-10 Grasp Ergonomics Evaluator.

Supports BOTH inference backends seamlessly:
  - `.onnx` (RECOMMENDED for CPU-only machines — zero PyTorch needed, ~15-21 ms/img!)
  - `.pt`   (PyTorch checkpoint trained on GPU)

Supports Dual-Branch Ensemble & Side-by-Side Diagnostics:
  - Visual Branch: Trained 8.71M ConvNeXt-Pico ONNX model (works even under heavy occlusion)
  - Geometry Branch: MediaPipe 3D world landmarks -> Biomechanical 0-10 formula (with 3D sanity gate)
  - Ensemble: Confidence-weighted fusion + automatic disagreement warning when |vis - geo| > 1.8

Run on standard CPU (zero PyTorch required):
    pip install -r requirements-cpu.txt
    python -m src.app --checkpoint models/yoho_v0_3.onnx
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
    comfort_level,
    evaluate_hand_ergonomics,
    generate_ergonomic_advice,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

DEFAULT_ONNX_REL_PATH = Path("models/yoho_v0_3.onnx")
DEFAULT_ONNX_RELEASE_URLS = (
    "https://github.com/feedseawave/YOHO/releases/download/v0.3.0/yoho_v0_3.onnx",
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_v0_3.onnx",
)


def ensure_checkpoint(
    checkpoint_path: str | Path,
    download_urls: Tuple[str, ...] = DEFAULT_ONNX_RELEASE_URLS,
) -> Path:
    """Return local checkpoint path, auto-downloading YOHO v0.3 ONNX (GitHub Releases -> HF Hub mirror) if absent."""
    path = Path(checkpoint_path)
    if path.exists():
        return path
    if path.suffix.lower() == ".onnx" and path.name == DEFAULT_ONNX_REL_PATH.name:
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[YOHO] Checkpoint not found at {path}. Downloading pretrained YOHO v0.3 ONNX (~33.8 MB)...")
        tmp_path = path.with_suffix(".onnx.part")
        last_exc: Optional[Exception] = None
        for url in download_urls:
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
            f"Failed to download pretrained YOHO v0.3 ONNX from all mirrors: {last_exc}\n"
            f"Please download yoho_v0_3.onnx manually from GitHub Releases or Hugging Face and place it at {path}."
        ) from last_exc
    raise FileNotFoundError(f"Checkpoint not found: {path}")


class _MediaPipeHandDetector:
    """Unified wrapper supporting MediaPipe Tasks HandLandmarker (>=0.10.20 / 1.x) and legacy solutions."""

    def __init__(self, task_model_path: Optional[Path] = None) -> None:
        self.mode: Optional[str] = None
        self.detector = None
        self.mp = None

        try:
            import mediapipe as mp  # type: ignore

            self.mp = mp
            # Prefer modern MediaPipe Tasks Vision API (required on mediapipe >= 1.0)
            if hasattr(mp, "tasks"):
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore

                if task_model_path is None:
                    task_model_path = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
                if not task_model_path.exists():
                    import urllib.request

                    task_model_path.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(task_model_path))

                options = mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(task_model_path)),
                    num_hands=1,
                    min_hand_detection_confidence=0.35,
                    min_hand_presence_confidence=0.35,
                )
                self.detector = mp_vision.HandLandmarker.create_from_options(options)
                self.mode = "tasks"
                return

            # Fallback to legacy mp.solutions.hands
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self.detector = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    min_detection_confidence=0.35,
                )
                self.mode = "solutions"
        except Exception as exc:
            print(f"[Warn] MediaPipe hand detector unavailable ({exc}); falling back to ONNX-only.")

    @property
    def available(self) -> bool:
        return self.detector is not None

    def detect(self, img_rgb: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run detection on RGB uint8 array; returns 2D px coords, 3D world coords, and anatomical handedness."""
        if not self.available:
            return None
        h, w = img_rgb.shape[:2]

        if self.mode == "tasks":
            mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
            res = self.detector.detect(mp_img)
            if not res.hand_landmarks:
                return None
            lms = res.hand_landmarks[0]
            uv = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
            world_xyz = (
                np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]], dtype=np.float32)
                if res.hand_world_landmarks else None
            )
            # Tasks API assumes standard non-mirrored photos: "Left" = anatomical left, "Right" = anatomical right.
            hand_label, conf = "right", 0.5
            if res.handedness and res.handedness[0]:
                cat = res.handedness[0][0]
                hand_label = "left" if str(cat.category_name).lower() == "left" else "right"
                conf = float(cat.score)
            return {"uv": uv, "world_xyz": world_xyz, "anatomical_hand": hand_label, "conf": conf}

        # Legacy solutions API (assumes mirrored selfie input -> inverted for non-mirrored photos)
        res = self.detector.process(img_rgb)
        if not res.multi_hand_landmarks:
            return None
        lms = res.multi_hand_landmarks[0].landmark
        uv = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
        world_xyz = (
            np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[0].landmark], dtype=np.float32)
            if res.multi_hand_world_landmarks else None
        )
        hand_label, conf = "right", 0.5
        if res.multi_handedness:
            cls = res.multi_handedness[0].classification[0]
            hand_label = "left" if cls.label == "Right" else "right"
            conf = float(cls.score)
        return {"uv": uv, "world_xyz": world_xyz, "anatomical_hand": hand_label, "conf": conf}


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
    """Pad an HxW RGB image to a centered square (side x side) without aspect distortion.

    Returns (square_rgb, pad_left, pad_top, side).
    """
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


class GraspErgonomicsPredictor:
    """Dual-backend (.onnx zero-PyTorch CPU or .pt PyTorch) + optional MediaPipe 3D ensemble."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        calibrator_path: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.backend = "onnx" if self.checkpoint_path.suffix.lower() == ".onnx" else "torch"
        self.img_size = 224
        self.ort_session = None
        self.model = None
        self.device = None

        self.num_scores = 6
        if self.backend == "onnx":
            import onnxruntime as ort  # type: ignore

            self.ort_session = ort.InferenceSession(
                str(self.checkpoint_path),
                providers=["CPUExecutionProvider"],
            )
            in_shape = self.ort_session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int):
                self.img_size = int(in_shape[2])
            out_shape = self.ort_session.get_outputs()[0].shape
            if len(out_shape) == 2 and isinstance(out_shape[1], int):
                self.num_scores = int(out_shape[1])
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

        self.calibrator: Optional[Dict[str, Any]] = None
        if calibrator_path and Path(calibrator_path).exists():
            with open(calibrator_path, "r", encoding="utf-8") as f:
                self.calibrator = json.load(f)

        self.mp_hands = _MediaPipeHandDetector()

    def detect_and_crop_hand(
        self,
        img_rgb: np.ndarray,
        auto_crop: bool = True,
        force_flip: bool = False,
    ) -> Dict[str, Any]:
        """Detect hand bounding box, handedness, and optional MediaPipe 3D world landmarks."""
        h, w = img_rgb.shape[:2]
        box = (0, 0, w, h)
        was_flipped = False
        status = "Direct full-image evaluation (aspect-preserving letterbox)"
        mp_detected = False
        mp_conf = 0.0
        mp_uv_orig: Optional[np.ndarray] = None
        mp_world_xyz: Optional[np.ndarray] = None
        anatomical_hand = "right"

        if self.mp_hands.available:
            det_res = self.mp_hands.detect(img_rgb)
            if det_res is not None:
                mp_detected = True
                mp_uv_orig = det_res["uv"]
                mp_world_xyz = det_res["world_xyz"]
                anatomical_hand = det_res["anatomical_hand"]
                mp_conf = det_res["conf"]

                if auto_crop:
                    xs = mp_uv_orig[:, 0]
                    ys = mp_uv_orig[:, 1]
                    cx = 0.5 * float(xs.min() + xs.max())
                    cy = 0.5 * float(ys.min() + ys.max())
                    # Expand by 2.1x and shift center slightly upward so the full phone overhang
                    # stays inside the crop even when holding near the bottom edge!
                    side = max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) * 2.1
                    side = max(side, min(h, w) * 0.45)
                    cy_shifted = cy - 0.14 * side
                    half = side * 0.5
                    x1 = int(max(0, round(cx - half)))
                    y1 = int(max(0, round(cy_shifted - half)))
                    x2 = int(min(w, round(cx + half)))
                    y2 = int(min(h, round(cy_shifted + half)))
                    # Enforce square aspect when possible
                    cw, ch = x2 - x1, y2 - y1
                    if cw > 16 and ch > 16:
                        box = (x1, y1, x2, y2)
                        status = "MediaPipe detected hand with wide device-preserving crop"

                # 6-score YOHO models are trained with 50% horizontal flip (natively ambidextrous),
                # so only auto-flip for legacy 5-score right-hand-only checkpoints.
                if self.num_scores < 6 and anatomical_hand == "left" and mp_conf > 0.65:
                    was_flipped = True
                    status += f" (detected left hand, conf {mp_conf:.2f}, mirrored)"
                else:
                    status += f" (detected {anatomical_hand} hand, conf {mp_conf:.2f})"
            elif auto_crop:
                status = "MediaPipe did not detect a clear hand; fell back to centered square crop + visual ONNX"
                side = min(h, w)
                x1 = (w - side) // 2
                y1 = (h - side) // 2
                box = (x1, y1, x1 + side, y1 + side)
        elif auto_crop:
            side = min(h, w)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            box = (x1, y1, x1 + side, y1 + side)
            status = "MediaPipe unavailable; using centered square crop + visual ONNX"

        if force_flip:
            was_flipped = not was_flipped
            anatomical_hand = "left" if anatomical_hand == "right" else "right"
            status += " (manual horizontal flip enabled)"

        x1, y1, x2, y2 = box
        crop = img_rgb[y1:y2, x1:x2]
        if was_flipped:
            crop = np.ascontiguousarray(crop[:, ::-1, :])

        return {
            "crop_rgb": crop,
            "box": box,
            "was_flipped": was_flipped,
            "status": status,
            "mp_detected": mp_detected,
            "mp_conf": mp_conf,
            "mp_uv_orig": mp_uv_orig,
            "mp_world_xyz": mp_world_xyz,
            "anatomical_hand": anatomical_hand,
        }

    def _forward_numpy(self, input_nchw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.backend == "onnx":
            assert self.ort_session is not None
            in_name = self.ort_session.get_inputs()[0].name
            scores, joint_strain, joints_2d = self.ort_session.run(None, {in_name: input_nchw})
            return scores[0], joint_strain[0], joints_2d[0]

        import torch

        assert self.model is not None and self.device is not None
        with torch.no_grad():
            tensor = torch.from_numpy(input_nchw).to(self.device)
            out = self.model(tensor)
            return (
                out["scores"][0].float().cpu().numpy(),
                out["joint_strain"][0].float().cpu().numpy(),
                out["joints_2d"][0].float().cpu().numpy(),
            )

    def predict(
        self,
        image: Image.Image,
        auto_crop: bool = True,
        force_flip: bool = False,
        mode: str = "ensemble",
        visual_weight: float = 0.55,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img_rgb = np.array(image.convert("RGB"))
        det = self.detect_and_crop_hand(img_rgb, auto_crop=auto_crop, force_flip=force_flip)
        box = det["box"]
        was_flipped = det["was_flipped"]

        # Branch 1: Trained Visual ONNX / PyTorch model (aspect-preserving square letterbox!)
        input_nchw, pad_l, pad_t, sq_side = _preprocess_crop_numpy(det["crop_rgb"], self.img_size)
        scores_vis, strain_vis, joints_2d_crop = self._forward_numpy(input_nchw)

        x1, y1, x2, y2 = box
        uv_vis = np.zeros_like(joints_2d_crop)
        if was_flipped:
            cw = max(1, x2 - x1)
            crop_x = joints_2d_crop[:, 0] * sq_side - pad_l
            uv_vis[:, 0] = x1 + (cw - crop_x)
        else:
            uv_vis[:, 0] = x1 + joints_2d_crop[:, 0] * sq_side - pad_l
        uv_vis[:, 1] = y1 + joints_2d_crop[:, 1] * sq_side - pad_t

        # Pad legacy 5-score v1 output to 6 scores with neutral 8.5 com_balance for uniform UI
        if len(scores_vis) == 5:
            scores_vis = np.append(scores_vis, np.float32(8.5))

        # Branch 2: Optional MediaPipe 3D world skeleton with Sanity Gate!
        scores_geo: Optional[np.ndarray] = None
        strain_geo: Optional[np.ndarray] = None
        mp_sanity_note = ""
        if det["mp_world_xyz"] is not None:
            is_sane, reason = check_hand_skeleton_sanity(det["mp_world_xyz"], handedness=det["anatomical_hand"])
            if is_sane:
                # Pass visual model's predicted CoM balance into MediaPipe geometry evaluation
                # since MediaPipe skeleton alone cannot see where the phone's center of mass is!
                vis_com = float(scores_vis[5]) if self.num_scores >= 6 else None
                ev_geo = evaluate_hand_ergonomics(
                    det["mp_world_xyz"],
                    handedness=det["anatomical_hand"],
                    com_balance=vis_com,
                )
                scores_geo = ev_geo.as_score_vector()
                strain_geo = ev_geo.joint_strain
            else:
                mp_sanity_note = f" (rejected distorted MediaPipe 3D skeleton: {reason}; switched to visual ONNX)"

        # Combine branches according to selected mode
        used_mode = "visual_only"
        disagreement = 0.0
        if mode == "geo_only" and scores_geo is not None and strain_geo is not None:
            scores_final = scores_geo.copy()
            strain_final = strain_geo.copy()
            uv_draw = det["mp_uv_orig"] if det["mp_uv_orig"] is not None else uv_vis
            used_mode = "geo_only"
        elif mode == "ensemble" and scores_geo is not None and strain_geo is not None:
            conf_factor = float(np.clip((det["mp_conf"] - 0.5) / 0.5, 0.2, 1.0)) if det["mp_conf"] > 0 else 0.8
            w_geo = (1.0 - float(np.clip(visual_weight, 0.0, 1.0))) * conf_factor
            w_vis = 1.0 - w_geo
            scores_final = w_vis * scores_vis + w_geo * scores_geo
            # Always keep visual CoM balance since MediaPipe cannot see the device
            scores_final[5] = scores_vis[5]
            strain_final = w_vis * strain_vis + w_geo * strain_geo
            uv_draw = uv_vis if self.num_scores >= 6 else (det["mp_uv_orig"] if det["mp_uv_orig"] is not None else uv_vis)
            used_mode = f"ensemble (visual {w_vis:.0%} + skeleton {w_geo:.0%})"
            disagreement = float(abs(scores_vis[0] - scores_geo[0]))
        else:
            scores_final = scores_vis.copy()
            strain_final = strain_vis.copy()
            uv_draw = uv_vis
            used_mode = "visual_only (YOHO ONNX)"

        # Optional lab subjective calibration on visual features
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

        overlay = self.render_overlay(img_rgb, box, uv_draw, strain_final)
        top3_idx = np.argsort(strain_final)[::-1][:3]
        top3_joints = [(JOINT_NAMES[int(i)], round(float(strain_final[int(i)]), 2)) for i in top3_idx]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "scores": scores_dict,
            "scores_raw": scores_vis,
            "scores_geo": scores_geo,
            "joint_strain": strain_final,
            "joints_2d_orig": uv_draw,
            "overlay_image": Image.fromarray(overlay),
            "detect_status": det["status"] + mp_sanity_note,
            "used_mode": used_mode,
            "disagreement": round(disagreement, 2),
            "is_calibrated": is_calibrated,
            "top3_strain_joints": top3_joints,
            "elapsed_ms": round(elapsed_ms, 1),
        }

    @staticmethod
    def render_overlay(
        img_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
        uv_orig: np.ndarray,
        joint_strain: np.ndarray,
    ) -> np.ndarray:
        canvas = img_rgb.copy()
        h, w = canvas.shape[:2]
        scale = max(1.0, min(h, w) / 480.0)
        x1, y1, x2, y2 = box

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 220, 255), max(1, int(1.5 * scale)))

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
    ("Visual YOHO ONNX (Occlusion-Robust + CoM Torque, Recommended)", "visual_only"),
    ("Dual-Branch Ensemble (Visual ONNX + Sanity-Gated MediaPipe 3D)", "ensemble"),
    ("MediaPipe 3D Skeleton Formula Only (Reference Baseline)", "geo_only"),
]


def build_gradio_demo(predictor: GraspErgonomicsPredictor) -> gr.Blocks:
    def run_single(
        image: Optional[Image.Image],
        auto_crop: bool,
        force_flip: bool,
        mode: str,
        vis_weight: float,
    ):
        if image is None:
            return None, "Please upload a photo of a hand holding a smartphone or handheld device.", None

        res = predictor.predict(
            image,
            auto_crop=auto_crop,
            force_flip=force_flip,
            mode=mode,
            visual_weight=vis_weight,
        )
        s = res["scores"]
        level_text, level_color = comfort_level(s["overall"])
        advice_list = generate_ergonomic_advice(s)

        cal_tag = "(Lab Subjective Calibration Active)" if res["is_calibrated"] else "(Biomechanical Baseline)"
        top_strain_str = ", ".join([f"`{name}` ({val:.2f})" for name, val in res["top3_strain_joints"]])
        advice_md = "\n".join([f"- {line}" for line in advice_list])

        disagree_md = ""
        if res["disagreement"] > 1.8:
            disagree_md = (
                f"\n> **Branch Disagreement Notice**: Visual ONNX and MediaPipe 3D scores differ by **{res['disagreement']:.1f} pts**, "
                "which can happen under severe screen occlusion or steep viewing angles. Inspect both branches below.\n"
            )

        summary_md = f"""
### Overall Grasp Comfort: <span style="color:{level_color}; font-size:1.5em;">**{s['overall']:.1f} / 10.0**</span>
**Rating Level:** {level_text} {cal_tag}  
**Inference Mode:** `{res['used_mode']}` | Backend: `{predictor.backend.upper()}` | Latency: **{res['elapsed_ms']:.1f} ms**  
**Detection Status:** {res['detect_status']}
{disagree_md}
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
            rows.append({
                "Ergonomic Dimension": SUBSCORE_LABELS[key],
                "Final Score (0-10)": s[key],
                "Visual ONNX Branch": round(float(vis_arr[idx]), 1),
                "MediaPipe 3D Branch": round(float(geo_arr[idx]), 1) if geo_arr is not None else "Not Detected",
            })
        table_df = pd.DataFrame(rows)
        return res["overlay_image"], summary_md, table_df

    def run_batch(
        files: Optional[List[Any]],
        auto_crop: bool,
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
                    img, auto_crop=auto_crop, force_flip=force_flip, mode=mode, visual_weight=vis_weight
                )
                s = res["scores"]
                level_text, _ = comfort_level(s["overall"])
                rows.append({
                    "filename": path.name,
                    "overall_0_10": s["overall"],
                    "rating_level": level_text,
                    "thumb_0_10": s["thumb"],
                    "finger_posture_0_10": s["finger_posture"],
                    "splay_synergy_0_10": s["splay_synergy"],
                    "grip_arch_0_10": s["grip_arch"],
                    "com_balance_0_10": s["com_balance"],
                    "visual_onnx_overall": round(float(res["scores_raw"][0]), 1),
                    "mediapipe_geo_overall": round(float(res["scores_geo"][0]), 1) if res["scores_geo"] is not None else "",
                    "branch_disagreement": res["disagreement"],
                    "top_strain_joint": res["top3_strain_joints"][0][0],
                })
            except Exception as exc:
                rows.append({"filename": path.name, "rating_level": f"Failed to read: {exc}"})

        df = pd.DataFrame(rows)
        tmp_csv = Path(tempfile.gettempdir()) / "yoho_batch_results.csv"
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        return df, str(tmp_csv)

    with gr.Blocks(title="YOHO — Grasp Ergonomics Evaluator (0-10)") as demo:
        gr.Markdown(
            """
            # YOHO (You Only Hold Once) — Single-Image Grasp Ergonomics Evaluator (0–10 Scale)
            Upload a photo of a hand holding a smartphone, controller, mouse, or handheld tool to evaluate **0–10 ergonomic comfort**, inspect **5 interpretable biomechanical dimensions** (including **Center-of-Mass tipping torque**), and visualize the **21-joint strain X-ray overlay**.
            """
        )

        with gr.Tab("Single-Photo Diagnosis"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", label="Upload Grasp Photo (Full Frame or Close-Up)")
                    in_mode = gr.Radio(choices=MODE_CHOICES, value="visual_only", label="Evaluation Mode")
                    in_weight = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.70, step=0.05,
                        label="Visual ONNX Weight in Ensemble Mode",
                    )
                    chk_crop = gr.Checkbox(
                        value=False,
                        label="Enable MediaPipe Auto-Crop (recommended for wide shots; keep OFF for close-up device photos to preserve full CoM framing)",
                    )
                    chk_flip = gr.Checkbox(value=False, label="Manual Horizontal Flip (optional for mirrored selfie captures)")
                    btn_eval = gr.Button("Evaluate Grasp", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="pil", label="21-Joint Strain X-Ray Overlay (Green -> Yellow -> Red)")
                    out_md = gr.Markdown()
                    out_table = gr.Dataframe(label="Sub-Score Breakdown (0–10)", interactive=False)

            btn_eval.click(
                fn=run_single,
                inputs=[in_img, chk_crop, chk_flip, in_mode, in_weight],
                outputs=[out_img, out_md, out_table],
            )

        with gr.Tab("Batch Evaluation (CSV Export)"):
            gr.Markdown("Upload multiple prototype / participant grasp photos at once to generate a 0–10 comparison table and export CSV.")
            in_files = gr.File(file_count="multiple", file_types=["image"], label="Upload Batch Photos")
            with gr.Row():
                b_mode = gr.Dropdown(choices=MODE_CHOICES, value="visual_only", label="Evaluation Mode")
                b_weight = gr.Slider(0.0, 1.0, value=0.70, step=0.05, label="Visual ONNX Weight")
            with gr.Row():
                b_crop = gr.Checkbox(value=False, label="Enable MediaPipe Auto-Crop (keep OFF for close-up device photos)")
                b_flip = gr.Checkbox(value=False, label="Flip All Images Horizontally")
            btn_batch = gr.Button("Run Batch Evaluation", variant="primary")
            out_batch_df = gr.Dataframe(label="Batch Results", interactive=False)
            out_csv = gr.File(label="Download CSV (Excel / SPSS / R Ready)")

            btn_batch.click(
                fn=run_batch,
                inputs=[in_files, b_crop, b_flip, b_mode, b_weight],
                outputs=[out_batch_df, out_csv],
            )

        with gr.Tab("Download ONNX Model"):
            gr.Markdown(
                f"""
                ### Download Lightweight CPU-Ready Model (Zero PyTorch Required)
                Currently loaded checkpoint: `{predictor.checkpoint_path.name}` (~8.71M params, ~15–21 ms/image on standard CPU).
                """
            )
            gr.File(value=str(predictor.checkpoint_path), label="Download Model Checkpoint")

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch Gradio UI for YOHO 0-10 Grasp Ergonomics Evaluation")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_ONNX_REL_PATH),
        help="Path to yoho_v0_3.onnx or best_model.pt (auto-downloads v0.3 ONNX if missing)",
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
