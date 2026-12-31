"""Interactive Gradio web app & Pure-ONNX Inference Engine for YOHO v2.0 — Musculoskeletal Grasp Evaluator.

Self-Contained Pure-ONNX Runtime (Zero PyTorch Required):
  - Stage 1 (`models/yoho_det.onnx`, 4.58M class-decoupled anchor-free BiFPN, 10-col output):
      Detects `0 / 1 / 2` human hands + handheld `device` boxes with per-class decoupled regression
      across wide shots, macro close-ups, and occluded grasps while rejecting open-world non-hand scenes.
  - Stage 2 (`models/yoho_biomech.onnx`, 10.83M ConvNeXt-Pico 64x64 FPN + 512-bin SimCC + v2.0 heads):
      Predicts sub-pixel 21/42-joint 2D skeletons, 2D-aligned refined 3D palm-normalized skeletons,
      6-group MyoHand `%MVC` activations, 5-finger object contact probabilities, 3D gravity viewing pitch,
      0-10 comfort scores, 21-joint load, handedness, and an independent `hand_presence` verification gate.
  - Stage 3 (`src/biomechanics.py`, Exact-BPP 23-DoF x 39-Muscle MyoHand Static Equilibrium):
      Couples predicted 3D pose + detected device CoM lever arm + 5-finger contact weights + 3D viewing pitch
      + user-configurable `device_mass_g` (default `200 g`) and `com_shift_ratio` to compute Newtonian tipping
      torque (`N*m`), anti-slip clamping force (`N`), `%MVC` recruitment across 39 hand/wrist muscles, and 0-10 scores.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .biomechanics import (
    DEFAULT_DEVICE_MASS_G,
    DEFAULT_PITCH_DEG,
    MUSCLE_GROUP_LABELS,
    MUSCLE_GROUP_NAMES,
    DeviceMechanicsSpec,
    ThreeCompartmentFatigueModel,
    assess_discomfort_risk,
    format_rohmert_endurance,
    rohmert_endurance_min,
    solve_device_com_mechanics,
    sweep_mass_discomfort_thresholds,
)
from .inference_utils import (
    DET_IMG_SIZE,
    INFERENCE_CROP_EXPAND,
    decode_detector_outputs,
    extract_hand_context_crop,
    letterbox_for_detector,
    map_crop_uv_to_image,
)
from .ergonomics import (
    HAND_BONES,
    JOINT_NAMES,
    SUBSCORE_LABELS,
    SUBSCORE_NAMES,
    check_hand_skeleton_sanity,
    combine_dual_hand_ergonomics,
    combine_overall_comfort,
    comfort_level,
    evaluate_hand_ergonomics,
    generate_ergonomic_advice,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

DEFAULT_BIOMECH_ONNX_REL = Path("models/yoho_biomech.onnx")
DEFAULT_DET_ONNX_REL = Path("models/yoho_det.onnx")


def extract_calibration_features(res: Dict[str, Any]) -> np.ndarray:
    """Extract the canonical 27-dim calibration feature vector `[scores_final (6), joint_strain (21)]`.

    Shared by both offline `src/calibrate.py` training and online `src/app.py` serving
    (single-hand and dual-hand) to guarantee zero train-serve feature skew.
    """
    if "scores_final" in res and res["scores_final"] is not None:
        scores_vec = np.asarray(res["scores_final"], dtype=np.float64).reshape(6)
    elif isinstance(res.get("scores"), dict):
        sc = res["scores"]
        scores_vec = np.array(
            [
                float(sc.get("overall", 0.0)),
                float(sc.get("thumb", 0.0)),
                float(sc.get("finger_posture", 0.0)),
                float(sc.get("splay_synergy", 0.0)),
                float(sc.get("grip_arch", 0.0)),
                float(sc.get("com_balance", 0.0)),
            ],
            dtype=np.float64,
        )
    else:
        scores_vec = np.asarray(res["scores_raw"], dtype=np.float64).reshape(6)
    strain_vec = np.asarray(res["joint_strain"], dtype=np.float64).reshape(21)
    return np.concatenate([scores_vec, strain_vec], axis=0)

BIOMECH_RELEASE_URLS = (
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_biomech.onnx",
    "https://github.com/feedseawave/YOHO/releases/download/v2.0.0/yoho_biomech.onnx",
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_biomech.safetensors",
    "https://github.com/feedseawave/YOHO/releases/download/v2.0.0/yoho_biomech.safetensors",
)
DET_RELEASE_URLS = (
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_det.onnx",
    "https://github.com/feedseawave/YOHO/releases/download/v2.0.0/yoho_det.onnx",
    "https://huggingface.co/feedseawave/YOHO/resolve/main/yoho_det.safetensors",
    "https://github.com/feedseawave/YOHO/releases/download/v2.0.0/yoho_det.safetensors",
)

# Verified SHA-256 digests for official YOHO v2.0.0 release weights.
EXPECTED_WEIGHT_SHA256: Dict[str, str] = {
    "yoho_det.onnx": "2e63fc82e71db9a0145f4c979b8342a9d8a5f6c2c4c348e5c554b6cba751ac00",
    "yoho_biomech.onnx": "2aff7a584fb1f7649f8071a48c0edb712ad7bd7aabec31940febf21f58144f32",
    "yoho_det.safetensors": "f470ed0659fa999e8ce72b5937c29f79ef1ed51c8f901b3c573fb6e1181b4594",
    "yoho_biomech.safetensors": "4615d114394d3c880f39d14fa7f9bc1a0ed1e6050cfdcb30eb4b8e580db79431",
}


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a local file."""
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weight_sha256(path: Path, expected_sha256: Optional[str] = None) -> str:
    """Verify SHA-256 integrity for known official weights; raises ValueError on mismatch."""
    expected = expected_sha256 if expected_sha256 is not None else EXPECTED_WEIGHT_SHA256.get(path.name)
    actual = compute_file_sha256(path)
    if expected is not None and actual.lower() != expected.lower():
        raise ValueError(
            f"SHA-256 integrity mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def _download_first_available(
    dest: Path,
    urls: Tuple[str, ...],
    verify_sha256: bool = True,
) -> Path:
    """Atomically download a weight file from the first reachable mirror and verify SHA-256."""
    expected = EXPECTED_WEIGHT_SHA256.get(dest.name) if verify_sha256 else None
    if dest.exists() and dest.stat().st_size > 100_000:
        if expected is not None:
            verify_weight_sha256(dest, expected)
        return dest
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_exc: Optional[Exception] = None
    for url in urls:
        if not url.endswith("/" + dest.name):
            continue
        try:
            print(f"[YOHO] Downloading {dest.name} from {url} ...")
            urllib.request.urlretrieve(url, str(tmp))
            if expected is not None:
                digest = verify_weight_sha256(tmp, expected)
                print(f"[YOHO] Verified SHA-256 ({digest[:16]}...) for {dest.name}.")
            tmp.replace(dest)
            print(f"[YOHO] Saved {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MB).")
            return dest
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_exc = exc
            print(f"[YOHO] Mirror failed ({exc}); trying next...")
    raise RuntimeError(f"Failed to download {dest.name} from mirrors: {last_exc}") from last_exc


def ensure_checkpoint(
    checkpoint_path: str | Path = DEFAULT_BIOMECH_ONNX_REL,
    download_urls: Tuple[str, ...] = BIOMECH_RELEASE_URLS,
    verify_sha256: bool = True,
) -> Path:
    """Return local biomech checkpoint path, auto-downloading & verifying official YOHO weights if absent."""
    path = Path(checkpoint_path)
    if path.exists():
        if verify_sha256 and path.name in EXPECTED_WEIGHT_SHA256:
            verify_weight_sha256(path)
        return path
    if path.name in ("yoho_biomech.onnx", "yoho_biomech.safetensors"):
        return _download_first_available(path, download_urls, verify_sha256=verify_sha256)
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _read_safetensors_metadata(path: Path) -> Dict[str, str]:
    """Read lightweight JSON __metadata__ from a .safetensors header without loading tensor payloads."""
    try:
        from safetensors import safe_open  # type: ignore

        with safe_open(str(path), framework="pt", device="cpu") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def _to_nchw_imagenet(img_rgb: np.ndarray) -> np.ndarray:
    arr = img_rgb.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(normed, axis=0).astype(np.float32)


def _strain_to_rgb(strain: float) -> Tuple[int, int, int]:
    s = float(np.clip(strain, 0.0, 1.0))
    if s < 0.5:
        t = s / 0.5
        return (
            int(34 + t * (234 - 34)),
            int(197 + t * (179 - 197)),
            int(94 + t * (8 - 94)),
        )
    t = (s - 0.5) / 0.5
    return (
        int(234 + t * (220 - 234)),
        int(179 + t * (38 - 179)),
        int(8 + t * (38 - 8)),
    )


class _YOHOPureOnnxDetector:
    """Stage-1 `hand` + `device` detector (`yoho_det.onnx` or `yoho_det.safetensors`) with tight-border rescue pass."""

    def __init__(
        self,
        det_onnx_path: Optional[str | Path] = None,
        hand_thresh: float = 0.34,
        device_thresh: float = 0.30,
        device: Optional[str] = None,
        verify_sha256: bool = True,
    ) -> None:
        self.hand_thresh = hand_thresh
        self.device_thresh = device_thresh
        self.session = None
        self.torch_model = None
        self.torch_device = None
        self.backend = "onnx"
        self.det_size = DET_IMG_SIZE

        if det_onnx_path is None:
            det_onnx_path = Path(__file__).resolve().parents[1] / DEFAULT_DET_ONNX_REL
        det_path = Path(det_onnx_path)
        if not det_path.exists():
            try:
                _download_first_available(det_path, DET_RELEASE_URLS, verify_sha256=verify_sha256)
            except Exception as exc:
                print(f"[Warn] Stage-1 detector {det_path} unavailable ({exc}); will use single-stage fallback.")
                return
        elif verify_sha256 and det_path.name in EXPECTED_WEIGHT_SHA256:
            verify_weight_sha256(det_path)

        suffix = det_path.suffix.lower()
        if suffix == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore

                self.session = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
                in_shape = self.session.get_inputs()[0].shape
                if len(in_shape) == 4 and isinstance(in_shape[2], int):
                    self.det_size = int(in_shape[2])
            except Exception as exc:
                print(f"[Warn] Failed to initialize Stage-1 ONNX detector ({exc}).")
        elif suffix in (".safetensors", ".pt", ".pth"):
            try:
                import torch
                from .detector import DET_BACKBONE, YOHODetectorNet

                self.backend = "torch"
                self.torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
                if suffix == ".safetensors":
                    from safetensors.torch import load_file  # type: ignore

                    meta = _read_safetensors_metadata(det_path)
                    fpn_dim = int(meta.get("fpn_dim", 96))
                    self.det_size = int(meta.get("img_size", DET_IMG_SIZE))
                    backbone = DET_BACKBONE
                    state_dict = load_file(str(det_path), device="cpu")
                else:
                    ckpt = torch.load(det_path, map_location="cpu", weights_only=True)
                    backbone = ckpt.get("backbone_name", DET_BACKBONE)
                    fpn_dim = int(ckpt.get("fpn_dim", 96))
                    self.det_size = int(ckpt.get("img_size", DET_IMG_SIZE))
                    state_dict = ckpt["model_state_dict"]

                is_decoupled = (
                    "reg_preds.0.weight" in state_dict
                    and int(state_dict["reg_preds.0.weight"].shape[0]) >= 8
                )
                model = YOHODetectorNet(
                    backbone_name=backbone,
                    pretrained=False,
                    fpn_dim=fpn_dim,
                    img_size=self.det_size,
                    class_decoupled=is_decoupled,
                )
                model.load_state_dict(state_dict, strict=True)
                self.torch_model = model.to(self.torch_device).eval()
            except Exception as exc:
                print(f"[Warn] Failed to initialize Stage-1 PyTorch/Safetensors detector ({exc}).")

    @property
    def available(self) -> bool:
        return (self.session is not None) or (self.torch_model is not None)

    def _run_pass(self, img_rgb: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        lb_rgb, meta = letterbox_for_detector(img_rgb, det_size=self.det_size)
        inp = _to_nchw_imagenet(lb_rgb)
        if self.backend == "onnx":
            assert self.session is not None
            in_name = self.session.get_inputs()[0].name
            raw = self.session.run(None, {in_name: inp})[0]
        else:
            import torch

            assert self.torch_model is not None and self.torch_device is not None
            with torch.no_grad():
                raw = self.torch_model(torch.from_numpy(inp).to(self.torch_device)).float().cpu().numpy()
        return decode_detector_outputs(
            raw,
            meta,
            hand_thresh=self.hand_thresh,
            device_thresh=self.device_thresh,
            nms_iou=0.45,
            max_hands=2,
            max_devices=3,
        )

    def detect(self, img_rgb: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Detect up to 2 hands + up to 3 devices (orig -> 35% replicate-padded close-up rescue)."""
        if not self.available:
            return [], []
        h, w = img_rgb.shape[:2]
        hands, devices = self._run_pass(img_rgb)

        if not hands:
            pad = int(round(max(h, w) * 0.35))
            padded = cv2.copyMakeBorder(img_rgb, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE)
            p_hands, p_devs = self._run_pass(padded)
            for item_list in (p_hands, p_devs):
                for d in item_list:
                    x1 = float(np.clip(d["bbox"][0] - pad, 0.0, w))
                    y1 = float(np.clip(d["bbox"][1] - pad, 0.0, h))
                    x2 = float(np.clip(d["bbox"][2] - pad, 0.0, w))
                    y2 = float(np.clip(d["bbox"][3] - pad, 0.0, h))
                    d["bbox"] = (x1, y1, x2, y2)
                    d["center"] = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
                    d["size"] = (x2 - x1, y2 - y1)
            p_hands = [d for d in p_hands if d["size"][0] >= 16.0 and d["size"][1] >= 16.0]
            if p_hands:
                hands = p_hands
            if not devices and p_devs:
                devices = [d for d in p_devs if d["size"][0] >= 18.0 and d["size"][1] >= 18.0]

        # Deduplicate overlapping double boxes on the exact same palm
        if len(hands) == 2:
            c0, c1 = hands[0]["center"], hands[1]["center"]
            s0 = max(hands[0]["size"])
            s1 = max(hands[1]["size"])
            if math.hypot(c0[0] - c1[0], c0[1] - c1[1]) < 0.34 * min(s0, s1):
                hands = [max(hands, key=lambda d: d["score"])]

        hands.sort(key=lambda d: d["center"][0])
        return hands, devices


def _match_device_mechanics(
    uv: np.ndarray,
    hand_span: float,
    devices: List[Dict[str, Any]],
    mass_g: float = DEFAULT_DEVICE_MASS_G,
    com_shift_ratio: float = 0.0,
    bilateral_support: float = 0.0,
    pitch_deg: float = DEFAULT_PITCH_DEG,
    finger_contact: Optional[Tuple[float, ...]] = None,
) -> Optional[Dict[str, Any]]:
    """Match a verified hand to the held device box and compute Newtonian CoM torque & DeviceMechanicsSpec."""
    if not devices:
        return None
    palm_pts = uv[[0, 5, 9, 13, 17]]
    gx, gy = float(np.mean(palm_pts[:, 0])), float(np.mean(palm_pts[:, 1]))

    best_dev: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    for dev in devices:
        x1, y1, x2, y2 = dev["bbox"]
        dw, dh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        dx_out = max(x1 - gx, 0.0, gx - x2)
        dy_out = max(y1 - gy, 0.0, gy - y2)
        d_box = float(np.hypot(dx_out, dy_out))
        if d_box <= 0.50 * max(dw, dh) and d_box < best_dist:
            best_dist = d_box
            best_dev = dev

    if best_dev is None:
        return None

    x1, y1, x2, y2 = best_dev["bbox"]
    dw, dh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    if dw > dh * 1.15:
        lat_oh = abs(pcx - gx) / dw
        vert_oh = (gy - pcy) / dh
        if lat_oh >= abs(vert_oh) * 0.72:
            is_landscape = True
            overhang = lat_oh
            width_r = float(np.clip((dh / max(hand_span, 1.0)) * 0.80, 0.62, 1.35))
            aspect = float(np.clip(dw / dh, 1.25, 2.50))
        else:
            is_landscape = False
            overhang = vert_oh * 0.85
            width_r = float(np.clip(max(1.08, (dw / max(hand_span, 1.0)) * 0.65), 0.85, 1.55))
            aspect = float(np.clip(dw / dh, 1.25, 2.50))
    else:
        is_landscape = False
        overhang = (gy - pcy) / dh
        width_r = float(np.clip((dw / max(hand_span, 1.0)) * 0.78, 0.68, 1.38))
        aspect = float(np.clip(dh / dw, 1.25, 2.50))

    fc_tuple = tuple(float(np.clip(v, 0.0, 1.0)) for v in finger_contact) if (finger_contact is not None and len(finger_contact) == 5) else None
    spec = DeviceMechanicsSpec(
        mass_g=mass_g,
        overhang_ratio=float(overhang),
        com_shift_ratio=com_shift_ratio,
        width_ratio=width_r,
        aspect_ratio=aspect,
        is_landscape=is_landscape,
        bilateral_support=bilateral_support,
        pitch_deg=pitch_deg,
        finger_contact=fc_tuple,
    )
    mech = solve_device_com_mechanics(
        overhang_ratio=spec.overhang_ratio or 0.0,
        width_ratio=spec.width_ratio,
        is_landscape=spec.is_landscape,
        mass_g=spec.mass_g,
        com_shift_ratio=spec.com_shift_ratio,
        aspect_ratio=spec.aspect_ratio,
        bilateral_support=spec.bilateral_support,
        pitch_deg=spec.pitch_deg,
        finger_contact=spec.finger_contact,
    )
    # Apply hardware com_shift_ratio visually to displayed CoM crosshair along major device axis
    shift_px_x = (com_shift_ratio * dw) if is_landscape else 0.0
    shift_px_y = 0.0 if is_landscape else (-com_shift_ratio * dh)

    return {
        "device": best_dev,
        "spec": spec,
        "mechanics": mech,
        "phys_com": float(mech["com_balance"]),
        "device_center": (pcx + shift_px_x, pcy + shift_px_y),
        "palm_center": (gx, gy),
        "overhang": float(overhang),
        "is_landscape": is_landscape,
    }


class GraspErgonomicsPredictor:
    """YOHO v1.0 Pure-ONNX 2-Stage Predictor (`yoho_det.onnx` + `yoho_biomech.onnx` + MyoHand 39-Muscle Solver)."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_BIOMECH_ONNX_REL,
        det_checkpoint_path: Optional[str | Path] = None,
        calibrator_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        presence_threshold: float = 0.48,
        verify_sha256: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if verify_sha256 and self.checkpoint_path.exists() and self.checkpoint_path.name in EXPECTED_WEIGHT_SHA256:
            verify_weight_sha256(self.checkpoint_path)
        self.backend = "onnx" if self.checkpoint_path.suffix.lower() == ".onnx" else "torch"
        self.img_size = 256
        self.ort_session = None
        self.model = None
        self.device = None
        self.num_scores = 6
        self.is_v1_biomech = False
        self.has_v2_heads = False
        self.has_presence_head = False
        self.presence_threshold = presence_threshold

        if self.backend == "onnx":
            import onnxruntime as ort  # type: ignore

            self.ort_session = ort.InferenceSession(str(self.checkpoint_path), providers=["CPUExecutionProvider"])
            in_shape = self.ort_session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int):
                self.img_size = int(in_shape[2])
            outs = self.ort_session.get_outputs()
            out_names = [o.name for o in outs]
            self.is_v1_biomech = "muscle_mvc" in out_names and "joints_3d" in out_names
            self.has_v2_heads = "finger_contact" in out_names and "gravity_pitch" in out_names
            self.has_presence_head = len(outs) >= 4
        else:
            import torch
            from .model import DEFAULT_BACKBONE, POSE_IMG_SIZE, GraspErgonomicsNet

            self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
            if self.checkpoint_path.suffix.lower() == ".safetensors":
                from safetensors.torch import load_file  # type: ignore

                meta = _read_safetensors_metadata(self.checkpoint_path)
                self.img_size = int(meta.get("img_size", POSE_IMG_SIZE))
                self.num_scores = int(meta.get("num_scores", 6))
                head_dim = int(meta.get("head_dim", 128))
                spatial_size = int(meta.get("spatial_size", 64))
                simcc_bins = int(meta.get("simcc_bins", 512))
                backbone_name = DEFAULT_BACKBONE
                state_dict = load_file(str(self.checkpoint_path), device="cpu")
            else:
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
                self.img_size = int(ckpt.get("img_size", POSE_IMG_SIZE))
                self.num_scores = int(ckpt.get("num_scores", 6))
                head_dim = int(ckpt.get("head_dim", 128))
                spatial_size = int(ckpt.get("spatial_size", 64))
                simcc_bins = int(ckpt.get("simcc_bins", 512))
                backbone_name = ckpt.get("backbone_name", DEFAULT_BACKBONE)
                state_dict = ckpt["model_state_dict"]

            enable_v2_heads = "head_contact.0.weight" in state_dict
            self.model = GraspErgonomicsNet(
                backbone_name=backbone_name,
                pretrained=False,
                head_dim=head_dim,
                num_scores=self.num_scores,
                spatial_size=spatial_size,
                simcc_bins=simcc_bins,
                enable_v2_heads=enable_v2_heads,
            )
            self.model.load_state_dict(state_dict, strict=True)
            self.model.to(self.device).eval()
            self.is_v1_biomech = True
            self.has_v2_heads = enable_v2_heads
            self.has_presence_head = True

        self.calibrator: Optional[Dict[str, Any]] = None
        if calibrator_path and Path(calibrator_path).exists():
            with open(calibrator_path, "r", encoding="utf-8") as f:
                self.calibrator = json.load(f)

        if det_checkpoint_path is None:
            if self.checkpoint_path.suffix.lower() == ".safetensors":
                cand_st = self.checkpoint_path.parent / "yoho_det.safetensors"
                cand_onnx = self.checkpoint_path.parent / "yoho_det.onnx"
                if cand_st.exists():
                    det_checkpoint_path = cand_st
                elif cand_onnx.exists():
                    det_checkpoint_path = cand_onnx
                else:
                    det_checkpoint_path = Path(__file__).resolve().parents[1] / DEFAULT_DET_ONNX_REL
            else:
                cand_sibling = self.checkpoint_path.parent / "yoho_det.onnx"
                det_checkpoint_path = cand_sibling if cand_sibling.exists() else (Path(__file__).resolve().parents[1] / DEFAULT_DET_ONNX_REL)
        self.detector = _YOHOPureOnnxDetector(
            det_onnx_path=det_checkpoint_path,
            device=device,
            verify_sha256=verify_sha256,
        )

    def _forward_crop(
        self, crop_rgb: np.ndarray
    ) -> Dict[str, Any]:
        input_nchw = _to_nchw_imagenet(crop_rgb)
        if self.backend == "onnx":
            assert self.ort_session is not None
            in_name = self.ort_session.get_inputs()[0].name
            outs = self.ort_session.run(None, {in_name: input_nchw})
            if self.is_v1_biomech:
                scores, mvc, strain, j2d, j3d, meta = [o[0] for o in outs[:6]]
                finger_contact = None
                gravity_pitch_deg = None
                if self.has_v2_heads and len(outs) >= 8:
                    finger_contact = np.clip(outs[6][0].astype(np.float32), 0.0, 1.0)
                    gp = outs[7][0].astype(np.float32)
                    gravity_pitch_deg = float(np.clip(math.degrees(math.atan2(float(gp[0]), float(gp[1]))), -75.0, 90.0))
                return {
                    "scores": scores.astype(np.float32),
                    "muscle_mvc": mvc.astype(np.float32),
                    "joint_strain": strain.astype(np.float32),
                    "joints_2d": j2d.astype(np.float32),
                    "joints_3d": j3d.astype(np.float32),
                    "hand_presence": float(meta[0]),
                    "is_right_prob": float(meta[1]),
                    "finger_contact": finger_contact,
                    "gravity_pitch_deg": gravity_pitch_deg,
                }
            # Legacy v0.4 / v0.3 fallback
            scores, strain, j2d = outs[0][0], outs[1][0], outs[2][0]
            pres = float(outs[3][0].reshape(-1)[0]) if len(outs) >= 4 else 1.0
            return {
                "scores": scores.astype(np.float32),
                "muscle_mvc": np.zeros(6, dtype=np.float32),
                "joint_strain": strain.astype(np.float32),
                "joints_2d": j2d.astype(np.float32),
                "joints_3d": None,
                "hand_presence": pres,
                "is_right_prob": 0.5,
                "finger_contact": None,
                "gravity_pitch_deg": None,
            }

        import torch

        assert self.model is not None and self.device is not None
        with torch.no_grad():
            out = self.model(torch.from_numpy(input_nchw).to(self.device))
            meta = out["hand_meta"][0].float().cpu().numpy()
            finger_contact = None
            gravity_pitch_deg = None
            if "finger_contact" in out and "gravity_pitch" in out:
                finger_contact = np.clip(out["finger_contact"][0].float().cpu().numpy(), 0.0, 1.0)
                gp = out["gravity_pitch"][0].float().cpu().numpy()
                gravity_pitch_deg = float(np.clip(math.degrees(math.atan2(float(gp[0]), float(gp[1]))), -75.0, 90.0))
            return {
                "scores": out["scores"][0].float().cpu().numpy(),
                "muscle_mvc": out["muscle_mvc"][0].float().cpu().numpy(),
                "joint_strain": out["joint_strain"][0].float().cpu().numpy(),
                "joints_2d": out["joints_2d"][0].float().cpu().numpy(),
                "joints_3d": out["joints_3d"][0].float().cpu().numpy(),
                "hand_presence": float(meta[0]),
                "is_right_prob": float(meta[1]),
                "finger_contact": finger_contact,
                "gravity_pitch_deg": gravity_pitch_deg,
            }

    def _evaluate_hand_candidate(
        self,
        img_rgb: np.ndarray,
        hand_bbox: Tuple[float, float, float, float],
        det_score: float,
        devices: List[Dict[str, Any]],
        device_mass_g: float,
        com_shift_ratio: float,
        bilateral_support: float,
        mode: str,
        visual_weight: float,
        forced_hand_label: Optional[str] = None,
        device_pitch_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        crop_rgb, crop_meta = extract_hand_context_crop(
            img_rgb, hand_bbox, out_size=self.img_size, expand=INFERENCE_CROP_EXPAND
        )
        pred = self._forward_crop(crop_rgb)
        uv_orig = map_crop_uv_to_image(pred["joints_2d"], crop_meta)

        scores_vis = pred["scores"]
        if len(scores_vis) == 5:
            scores_vis = np.append(scores_vis, np.float32(8.5))
        mvc_vis = pred["muscle_mvc"]
        strain_vis = pred["joint_strain"]
        j3d = pred["joints_3d"]
        presence = pred["hand_presence"]
        finger_contact_arr = pred.get("finger_contact")
        pred_pitch_deg = pred.get("gravity_pitch_deg")
        eff_pitch_deg = (
            float(device_pitch_deg)
            if device_pitch_deg is not None
            else (float(pred_pitch_deg) if pred_pitch_deg is not None else DEFAULT_PITCH_DEG)
        )
        anatomical_hand = forced_hand_label or ("right" if pred["is_right_prob"] >= 0.5 else "left")

        xs, ys = uv_orig[:, 0], uv_orig[:, 1]
        hand_span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 24.0)

        # Match detected device box -> exact Newtonian torque & DeviceMechanicsSpec (v2.0 contact & pitch aware!)
        dev_match = _match_device_mechanics(
            uv_orig,
            hand_span=hand_span,
            devices=devices,
            mass_g=device_mass_g,
            com_shift_ratio=com_shift_ratio,
            bilateral_support=bilateral_support,
            pitch_deg=eff_pitch_deg,
            finger_contact=tuple(float(v) for v in finger_contact_arr) if finger_contact_arr is not None else None,
        )

        # True 23-DoF x 39-Muscle MyoHand Static Equilibrium Solver on predicted 3D skeleton!
        ev_myohand = None
        sanity_note = ""
        if j3d is not None:
            is_sane, reason = check_hand_skeleton_sanity(j3d, handedness=anatomical_hand)
            if is_sane:
                if dev_match is not None:
                    ev_myohand = evaluate_hand_ergonomics(
                        j3d, handedness=anatomical_hand, device_spec=dev_match["spec"]
                    )
                else:
                    # Bare hand / no detected device: match training prior (zero external gravity load)
                    ev_myohand = evaluate_hand_ergonomics(
                        j3d,
                        handedness=anatomical_hand,
                        com_balance=None,
                        device_spec=None,
                    )
            else:
                sanity_note = f" (3D sanity check: {reason})"

        disagreement = 0.0
        if mode == "myohand_only" and ev_myohand is not None:
            scores_final = ev_myohand.as_score_vector()
            mvc_final = ev_myohand.muscle_group_mvc.copy()
            strain_final = ev_myohand.joint_strain.copy()
            used_mode = "myohand_39muscle_qp"
        elif mode == "ensemble" and ev_myohand is not None:
            w_vis = float(np.clip(visual_weight, 0.0, 1.0))
            w_bio = 1.0 - w_vis
            scores_bio = ev_myohand.as_score_vector()
            scores_final = w_vis * scores_vis + w_bio * scores_bio
            if dev_match is not None:
                # Ground CoM balance strongly in Newtonian mass*g*lever_arm physics!
                scores_final[5] = 0.72 * float(dev_match["phys_com"]) + 0.28 * float(scores_vis[5])
            else:
                scores_final[5] = float(ev_myohand.com_balance)
            scores_final[0] = combine_overall_comfort(
                float(scores_final[1]), float(scores_final[2]),
                float(scores_final[3]), float(scores_final[4]),
                com_balance=float(scores_final[5]),
            )
            mvc_final = 0.45 * mvc_vis + 0.55 * ev_myohand.muscle_group_mvc
            strain_final = w_vis * strain_vis + w_bio * ev_myohand.joint_strain
            disagreement = float(abs(scores_vis[0] - scores_bio[0]))
            used_mode = f"pure_onnx_myohand (neural {w_vis:.0%} + 39-muscle QP {w_bio:.0%})"
        else:
            scores_final = scores_vis.copy()
            if dev_match is not None:
                scores_final[5] = 0.70 * float(dev_match["phys_com"]) + 0.30 * float(scores_vis[5])
                scores_final[0] = combine_overall_comfort(
                    float(scores_final[1]), float(scores_final[2]),
                    float(scores_final[3]), float(scores_final[4]),
                    com_balance=float(scores_final[5]),
                )
            mvc_final = mvc_vis.copy()
            strain_final = strain_vis.copy()
            used_mode = "visual_simcc_onnx"

        # Physical mechanics dictionary (N*m torque, mm lever arm, N grip force, peak %MVC)
        if ev_myohand is not None:
            mechanics = {
                "device_mass_g": round(float(device_mass_g), 1),
                "tipping_torque_nm": round(float(ev_myohand.tipping_torque_nm), 4),
                "lever_arm_mm": round(float(ev_myohand.lever_arm_mm), 1),
                "required_grip_force_n": round(float(ev_myohand.required_grip_force_n), 2),
                "peak_mvc_pct": round(float(max(ev_myohand.peak_mvc_pct, float(np.max(mvc_final)))), 1),
            }
        elif dev_match is not None:
            m = dev_match["mechanics"]
            mechanics = {
                "device_mass_g": round(float(device_mass_g), 1),
                "tipping_torque_nm": float(m["tipping_torque_nm"]),
                "lever_arm_mm": float(m["lever_arm_mm"]),
                "required_grip_force_n": float(m["required_grip_force_n"]),
                "peak_mvc_pct": round(float(max(m["device_peak_mvc_pct"], float(np.max(mvc_final)))), 1),
            }
        else:
            mechanics = {
                "device_mass_g": round(float(device_mass_g), 1),
                "tipping_torque_nm": 0.0,
                "lever_arm_mm": 0.0,
                "required_grip_force_n": 0.0,
                "peak_mvc_pct": round(float(np.max(mvc_final)), 1),
            }

        scores_dict = {
            "overall": round(float(scores_final[0]), 1),
            "thumb": round(float(scores_final[1]), 1),
            "finger_posture": round(float(scores_final[2]), 1),
            "splay_synergy": round(float(scores_final[3]), 1),
            "grip_arch": round(float(scores_final[4]), 1),
            "com_balance": round(float(scores_final[5]), 1),
        }
        mvc_dict = {
            name: round(float(mvc_final[i]), 1) for i, name in enumerate(MUSCLE_GROUP_NAMES)
        }
        top3_idx = np.argsort(strain_final)[::-1][:3]
        top3_joints = [(JOINT_NAMES[int(i)], round(float(strain_final[int(i)]), 2)) for i in top3_idx]

        ibx = (
            int(round(hand_bbox[0])),
            int(round(hand_bbox[1])),
            int(round(hand_bbox[2])),
            int(round(hand_bbox[3])),
        )
        fc_dict = (
            {
                name: round(float(finger_contact_arr[i]), 3)
                for i, name in enumerate(("thumb", "index", "middle", "ring", "pinky"))
            }
            if finger_contact_arr is not None
            else None
        )
        return {
            "box": ibx,
            "det_score": round(float(det_score), 3),
            "anatomical_hand": anatomical_hand,
            "is_right_prob": round(float(pred["is_right_prob"]), 3),
            "scores": scores_dict,
            "scores_raw": scores_vis,
            "scores_final": scores_final.astype(np.float32),
            "scores_geo": ev_myohand.as_score_vector() if ev_myohand is not None else None,
            "muscle_mvc": mvc_dict,
            "muscle_mvc_raw": mvc_final,
            "mechanics": mechanics,
            "finger_contact": fc_dict,
            "predicted_pitch_deg": round(float(pred_pitch_deg), 1) if pred_pitch_deg is not None else None,
            "effective_pitch_deg": round(float(eff_pitch_deg), 1),
            "joint_strain": strain_final,
            "joints_2d_orig": uv_orig,
            "joints_3d": j3d,
            "hand_presence": round(float(presence), 3),
            "dev_match": dev_match,
            "used_mode": used_mode,
            "disagreement": round(disagreement, 2),
            "is_calibrated": False,
            "top3_strain_joints": top3_joints,
            "sanity_note": sanity_note,
        }

    def predict(
        self,
        image: Image.Image,
        auto_crop: bool = True,
        force_flip: bool = False,
        mode: str = "ensemble",
        visual_weight: float = 0.55,
        dual_hand: bool = True,
        device_mass_g: float = DEFAULT_DEVICE_MASS_G,
        com_shift_ratio: float = 0.0,
        device_pitch_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate 0, 1, or 2 hands via the Pure-ONNX + MyoHand 39-Muscle pipeline."""
        t0 = time.perf_counter()
        img_rgb = np.array(image.convert("RGB"))
        if force_flip:
            img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
        h, w = img_rgb.shape[:2]

        det_hands, det_devices = self.detector.detect(img_rgb) if self.detector.available else ([], [])
        if not dual_hand and len(det_hands) > 1:
            det_hands = [max(det_hands, key=lambda d: d["score"])]

        # Bilateral support factor if 2 well-separated hands are detected
        bilat = 0.0
        if len(det_hands) >= 2:
            dx = abs(det_hands[0]["center"][0] - det_hands[1]["center"][0]) / max(w, 1)
            dy = abs(det_hands[0]["center"][1] - det_hands[1]["center"][1]) / max(h, 1)
            sep = math.hypot(dx, dy)
            bilat = float(np.clip((sep - 0.06) / 0.16, 0.35, 1.0))

        # Double-gated verification of each detected hand via Stage-2 `hand_presence`
        verified_hands: List[Dict[str, Any]] = []
        for dh in det_hands:
            cand = self._evaluate_hand_candidate(
                img_rgb,
                hand_bbox=dh["bbox"],
                det_score=dh["score"],
                devices=det_devices,
                device_mass_g=device_mass_g,
                com_shift_ratio=com_shift_ratio,
                bilateral_support=bilat,
                mode=mode,
                visual_weight=visual_weight,
                device_pitch_deg=device_pitch_deg,
            )
            if cand["hand_presence"] >= self.presence_threshold and (dh["score"] * cand["hand_presence"]) >= 0.20:
                verified_hands.append(cand)

        # Disambiguate left vs right label if 2 hands predicted identical side
        if len(verified_hands) == 2 and verified_hands[0]["anatomical_hand"] == verified_hands[1]["anatomical_hand"]:
            verified_hands[0]["anatomical_hand"] = "left"
            verified_hands[1]["anatomical_hand"] = "right"

        status_notes: List[str] = []
        com_overlay: Optional[Dict[str, Any]] = None
        skeleton_visible = True

        if len(verified_hands) == 2:
            status_notes.append(
                f"Dual-hand grasp ({verified_hands[0]['anatomical_hand']} + {verified_hands[1]['anatomical_hand']}, "
                f"42 SimCC joints, MyoHand 39-muscle equilibrium, {device_mass_g:.0f}g)"
            )
            if det_devices:
                com_overlay = {"device": det_devices[0], "draw_lever": False}
        elif len(verified_hands) == 1:
            vh = verified_hands[0]
            dm = vh["dev_match"]
            if dm is not None:
                com_overlay = {**dm, "draw_lever": True}
                status_notes.append(
                    f"Single-hand ({vh['anatomical_hand']}, det={vh['det_score']:.2f}, pres={vh['hand_presence']:.2f}) | "
                    f"Newtonian CoM torque={vh['mechanics']['tipping_torque_nm']:.3f} N·m ({device_mass_g:.0f}g)"
                )
            else:
                status_notes.append(
                    f"Single-hand ({vh['anatomical_hand']}, det={vh['det_score']:.2f}, pres={vh['hand_presence']:.2f}) | "
                    f"no handheld device detected (bare-hand posture only)"
                )
            if vh["sanity_note"]:
                status_notes.append(vh["sanity_note"].strip())
        elif det_devices:
            # 0 verified hands, 1+ device: cleanly refuse standalone devices with no supporting hand
            dev = det_devices[0]
            com_overlay = {"device": dev, "draw_lever": False, "occluded": False}
            status_notes.append(
                f"Standalone handheld device detected without a visible supporting human hand "
                f"(device={dev['score']:.2f})."
            )
        elif not self.detector.available:
            # Fallback ONLY when yoho_det.onnx is absent (e.g. legacy single-file checkpoint test)
            full_cand = self._evaluate_hand_candidate(
                img_rgb,
                hand_bbox=(0.0, 0.0, float(w), float(h)),
                det_score=1.0,
                devices=[],
                device_mass_g=device_mass_g,
                com_shift_ratio=com_shift_ratio,
                bilateral_support=0.0,
                mode=mode,
                visual_weight=visual_weight,
            )
            if full_cand["hand_presence"] >= 0.65:
                verified_hands.append(full_cand)
                status_notes.append("Single-stage fallback (yoho_det.onnx not loaded)")
            else:
                status_notes.append("No valid hand grasp detected.")
        else:
            status_notes.append(
                "No hand or handheld device detected. Please upload a photo showing one or both hands holding a device."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not verified_hands:
            canvas_ref = self.render_device_com(img_rgb, com_overlay) if com_overlay is not None else img_rgb
            return {
                "valid_grasp": False,
                "num_hands": 0,
                "skeleton_visible": False,
                "hand_presence": 0.0,
                "scores": {k: 0.0 for k in SUBSCORE_NAMES},
                "scores_raw": np.zeros(6, dtype=np.float32),
                "scores_geo": None,
                "muscle_mvc": {k: 0.0 for k in MUSCLE_GROUP_NAMES},
                "mechanics": {
                    "device_mass_g": device_mass_g,
                    "tipping_torque_nm": 0.0,
                    "lever_arm_mm": 0.0,
                    "required_grip_force_n": 0.0,
                    "peak_mvc_pct": 0.0,
                },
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

        canvas = img_rgb.copy()
        if com_overlay is not None:
            canvas = self.render_device_com(canvas, com_overlay)
        if skeleton_visible:
            for hr in verified_hands:
                tag = f"{hr['anatomical_hand'].upper()} {hr['mechanics']['peak_mvc_pct']:.0f}% MVC" if len(verified_hands) == 2 else None
                draw_box = hr["box"] if len(verified_hands) == 2 else (0, 0, w, h)
                canvas = self.render_overlay(canvas, draw_box, hr["joints_2d_orig"], hr["joint_strain"], label=tag)

        def _sweep_thresholds_for_hands(hands_list: List[Dict[str, Any]]) -> Dict[str, Optional[int]]:
            def eval_mass(mg: float) -> Dict[str, Any]:
                peaks, torques, clamps, max_st = [], [], [], []
                for h_item in hands_list:
                    dm_i = h_item.get("dev_match")
                    if dm_i is not None:
                        sp = dm_i["spec"]
                        m_i = solve_device_com_mechanics(
                            overhang_ratio=sp.overhang_ratio or 0.0,
                            width_ratio=sp.width_ratio,
                            is_landscape=sp.is_landscape,
                            mass_g=mg,
                            com_shift_ratio=sp.com_shift_ratio,
                            aspect_ratio=sp.aspect_ratio,
                            bilateral_support=sp.bilateral_support,
                            pitch_deg=sp.pitch_deg,
                            finger_contact=sp.finger_contact,
                        )
                        ref_m = dm_i["mechanics"]
                        posture_p = max(0.0, float(h_item["mechanics"]["peak_mvc_pct"]) - 0.85 * float(ref_m["device_peak_mvc_pct"]))
                        pk = min(100.0, 0.55 * posture_p + 0.95 * float(m_i["device_peak_mvc_pct"]))
                        peaks.append(pk)
                        torques.append(float(m_i["tipping_torque_nm"]))
                        clamps.append(float(m_i["required_grip_force_n"]))
                    else:
                        scale = mg / max(device_mass_g, 10.0)
                        peaks.append(min(100.0, float(h_item["mechanics"]["peak_mvc_pct"]) * (0.45 + 0.55 * scale)))
                        torques.append(float(h_item["mechanics"]["tipping_torque_nm"]) * scale)
                        clamps.append(float(h_item["mechanics"]["required_grip_force_n"]) * scale)
                    max_st.append(float(np.max(h_item["joint_strain"])))
                return assess_discomfort_risk(
                    peak_mvc_pct=max(peaks),
                    tipping_torque_nm=max(torques),
                    required_grip_force_n=sum(clamps),
                    max_joint_strain=max(max_st),
                )
            return sweep_mass_discomfort_thresholds(eval_mass, min_mass_g=60, max_mass_g=650, step_g=10)

        if len(verified_hands) == 1:
            hr = verified_hands[0]
            risk = assess_discomfort_risk(
                peak_mvc_pct=float(hr["mechanics"]["peak_mvc_pct"]),
                tipping_torque_nm=float(hr["mechanics"]["tipping_torque_nm"]),
                required_grip_force_n=float(hr["mechanics"]["required_grip_force_n"]),
                max_joint_strain=float(np.max(hr["joint_strain"])),
                group_mvc=list(hr["muscle_mvc"].values()),
            )
            mass_thresh = _sweep_thresholds_for_hands(verified_hands)
            out_single = {
                "valid_grasp": True,
                "num_hands": 1,
                "skeleton_visible": skeleton_visible,
                "hand_presence": hr["hand_presence"],
                "scores": dict(hr["scores"]),
                "scores_raw": hr["scores_raw"],
                "scores_final": hr["scores_final"],
                "scores_geo": hr["scores_geo"],
                "muscle_mvc": hr["muscle_mvc"],
                "mechanics": hr["mechanics"],
                "risk": risk,
                "mass_thresholds": mass_thresh,
                "joint_strain": hr["joint_strain"],
                "joints_2d_orig": hr["joints_2d_orig"],
                "hands": verified_hands,
                "overlay_image": Image.fromarray(canvas),
                "detect_status": " | ".join(status_notes),
                "used_mode": hr["used_mode"],
                "disagreement": hr["disagreement"],
                "is_calibrated": False,
                "top3_strain_joints": hr["top3_strain_joints"],
                "elapsed_ms": elapsed_ms,
            }
            if self.calibrator is not None:
                feat_vec = extract_calibration_features(out_single)
                coef = np.asarray(self.calibrator["coef"], dtype=np.float64)
                if len(coef) == len(feat_vec):
                    cal_val = float(np.clip(np.dot(feat_vec, coef) + float(self.calibrator["intercept"]), 0.0, 10.0))
                    out_single["scores"]["overall"] = round(cal_val, 1)
                    out_single["is_calibrated"] = True
            return out_single

        # Dual-hand combined summary
        palm_centers = [
            (float(hr["joints_2d_orig"][9, 0]) / max(w, 1), float(hr["joints_2d_orig"][9, 1]) / max(h, 1))
            for hr in verified_hands
        ]
        merged_scores = combine_dual_hand_ergonomics([hr["scores"] for hr in verified_hands], palm_centers)
        merged_raw = np.mean([hr["scores_raw"] for hr in verified_hands], axis=0)
        merged_final = np.array(
            [
                merged_scores["overall"],
                merged_scores["thumb"],
                merged_scores["finger_posture"],
                merged_scores["splay_synergy"],
                merged_scores["grip_arch"],
                merged_scores["com_balance"],
            ],
            dtype=np.float32,
        )

        merged_mvc = {
            k: round(max(verified_hands[0]["muscle_mvc"][k], verified_hands[1]["muscle_mvc"][k]), 1)
            for k in MUSCLE_GROUP_NAMES
        }
        merged_mech = {
            "device_mass_g": round(float(device_mass_g), 1),
            "tipping_torque_nm": round(max(hr["mechanics"]["tipping_torque_nm"] for hr in verified_hands), 4),
            "lever_arm_mm": round(max(hr["mechanics"]["lever_arm_mm"] for hr in verified_hands), 1),
            "required_grip_force_n": round(sum(hr["mechanics"]["required_grip_force_n"] for hr in verified_hands), 2),
            "peak_mvc_pct": round(max(hr["mechanics"]["peak_mvc_pct"] for hr in verified_hands), 1),
        }
        merged_strain = np.maximum(verified_hands[0]["joint_strain"], verified_hands[1]["joint_strain"])
        merged_risk = assess_discomfort_risk(
            peak_mvc_pct=float(merged_mech["peak_mvc_pct"]),
            tipping_torque_nm=float(merged_mech["tipping_torque_nm"]),
            required_grip_force_n=float(merged_mech["required_grip_force_n"]),
            max_joint_strain=float(np.max(merged_strain)),
            group_mvc=list(merged_mvc.values()),
        )
        mass_thresh = _sweep_thresholds_for_hands(verified_hands)

        all_joint_strains: List[Tuple[str, float]] = []
        for hr in verified_hands:
            prefix = "L:" if hr["anatomical_hand"] == "left" else "R:"
            for j_idx in range(21):
                all_joint_strains.append((f"{prefix}{JOINT_NAMES[j_idx]}", round(float(hr["joint_strain"][j_idx]), 2)))
        all_joint_strains.sort(key=lambda x: x[1], reverse=True)

        out_dual = {
            "valid_grasp": True,
            "num_hands": 2,
            "skeleton_visible": True,
            "hand_presence": round(float(min(hr["hand_presence"] for hr in verified_hands)), 3),
            "scores": dict(merged_scores),
            "scores_raw": merged_raw,
            "scores_final": merged_final,
            "scores_geo": None,
            "muscle_mvc": merged_mvc,
            "mechanics": merged_mech,
            "risk": merged_risk,
            "mass_thresholds": mass_thresh,
            "joint_strain": merged_strain,
            "joints_2d_orig": verified_hands[0]["joints_2d_orig"],
            "hands": verified_hands,
            "overlay_image": Image.fromarray(canvas),
            "detect_status": " | ".join(status_notes),
            "used_mode": f"dual_hand ({verified_hands[0]['used_mode']})",
            "disagreement": max(hr["disagreement"] for hr in verified_hands),
            "is_calibrated": False,
            "top3_strain_joints": all_joint_strains[:3],
            "elapsed_ms": elapsed_ms,
        }
        if self.calibrator is not None:
            feat_vec = extract_calibration_features(out_dual)
            coef = np.asarray(self.calibrator["coef"], dtype=np.float64)
            if len(coef) == len(feat_vec):
                cal_val = float(np.clip(np.dot(feat_vec, coef) + float(self.calibrator["intercept"]), 0.0, 10.0))
                out_dual["scores"]["overall"] = round(cal_val, 1)
                out_dual["is_calibrated"] = True
        return out_dual

    @staticmethod
    def render_device_com(img_rgb: np.ndarray, com_overlay: Dict[str, Any]) -> np.ndarray:
        canvas = img_rgb.copy()
        h, w = canvas.shape[:2]
        scale = max(1.0, min(h, w) / 480.0)
        raw_box = com_overlay["device"].get("bbox", com_overlay["device"].get("box", (0, 0, 0, 0)))
        dx1, dy1, dx2, dy2 = [int(round(v)) for v in raw_box]
        cyan = (56, 189, 248)
        thick = max(1, int(1.8 * scale))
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
                cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (255, 255, 255), thick, cv2.LINE_AA)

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
    ("Pure-ONNX SimCC + MyoHand 39-Muscle Equilibrium (Recommended)", "ensemble"),
    ("Visual SimCC ONNX + Newtonian Device CoM", "visual_only"),
    ("MyoHand 39-Muscle 3D Static Solver Only", "myohand_only"),
]


def build_gradio_demo(predictor: GraspErgonomicsPredictor) -> Any:
    import gradio as gr
    import pandas as pd
    def run_single(
        image: Optional[Image.Image],
        device_mass_g: float,
        com_shift_ratio: float,
        device_pitch_deg: float,
        dual_hand: bool,
        force_flip: bool,
        mode: str,
        vis_weight: float,
    ):
        if image is None:
            return None, "Please upload a photo of one or both hands holding a smartphone or handheld device.", None, None

        res = predictor.predict(
            image,
            force_flip=force_flip,
            mode=mode,
            visual_weight=vis_weight,
            dual_hand=dual_hand,
            device_mass_g=device_mass_g,
            com_shift_ratio=com_shift_ratio,
            device_pitch_deg=device_pitch_deg,
        )
        if not res["valid_grasp"]:
            refusal_md = (
                "### No Valid Handheld Grasp Detected\n"
                f"**Status:** {res['detect_status']}  \n"
                f"**Latency:** {res['elapsed_ms']:.1f} ms"
            )
            return res["overlay_image"], refusal_md, pd.DataFrame(), pd.DataFrame()

        s = res["scores"]
        mech = res["mechanics"]
        mvc = res["muscle_mvc"]
        risk = res["risk"]
        mt = res["mass_thresholds"]
        risk_color = {"safe": "#16a34a", "elevated": "#d97706", "discomfort": "#dc2626"}[risk["level"]]
        safe_g = f"<= {mt['sustained_limit_g']} g" if mt["sustained_limit_g"] is not None else "Already >15% MVC at 60 g"
        disc_g = f">= {mt['discomfort_onset_g']} g" if mt["discomfort_onset_g"] is not None else "> 650 g"
        triggers_md = "\n".join([f"- {t}" for t in risk["triggers"]]) if risk["triggers"] else "- All mechanical and musculoskeletal thresholds within sustained-hold limits."
        top_strain_str = ", ".join([f"`{name}` ({int(round(val * 100))}%)" for name, val in res["top3_strain_joints"]])

        summary_md = f"""
### Peak Muscle Load: <span style="color:{risk_color}; font-size:1.5em;">**{mech['peak_mvc_pct']:.1f}% MVC**</span> — {risk['badge']}
**Discomfort Assessment:** {risk['headline']}  
**Mass Tolerance Budget (`60–650 g`):** Sustained Safe **`{safe_g}`** | Potential Discomfort **`{disc_g}`**  
**Newtonian Mechanics (`{mech['device_mass_g']:.0f} g`):** Tipping Torque **`{mech['tipping_torque_nm']:.3f} N·m`** | Lever Arm **`{mech['lever_arm_mm']:.1f} mm`** | Anti-Slip Clamp **`{mech['required_grip_force_n']:.2f} N`** | Rohmert Hold **`{risk['endurance_label']}`**  
**Hands:** `{res['num_hands']}` | **Presence:** `{res['hand_presence']:.2f}` | **Engine:** `{res['used_mode']}` | **Latency:** **{res['elapsed_ms']:.1f} ms**

---
#### Triggered Thresholds
{triggers_md}

#### Peak Joint Kinematic Load
{top_strain_str}
"""
        mech_rows = [
            {"Physical Metric": "Tipping Torque (N·m)", "Value": f"{mech['tipping_torque_nm']:.3f} N·m", "Sustained Reference": "<= 0.045 N·m"},
            {"Physical Metric": "CoM Lever Arm (mm)", "Value": f"{mech['lever_arm_mm']:.1f} mm", "Sustained Reference": "Minimized near palm CoM"},
            {"Physical Metric": "Anti-Slip Clamp Force (N)", "Value": f"{mech['required_grip_force_n']:.2f} N", "Sustained Reference": "<= 5.0 N"},
            {"Physical Metric": "Rohmert Endurance", "Value": risk["endurance_label"], "Sustained Reference": ">15 min at <=15% MVC"},
            {"Physical Metric": "Mass Budget (Safe / Discomfort)", "Value": f"{safe_g} / {disc_g}", "Sustained Reference": f"Evaluated at {mech['device_mass_g']:.0f} g"},
        ]
        mvc_rows = [
            {
                "MyoHand Muscle Group": MUSCLE_GROUP_LABELS[k],
                "Estimated Recruitment (%MVC)": f"{mvc[k]:.1f}%",
                "Rohmert Endurance Zone": "Effortless (<8%)" if mvc[k] < 8.0 else ("Sustained OK (8-15%)" if mvc[k] <= 15.0 else "Fatigue Risk (>15%)"),
            }
            for k in MUSCLE_GROUP_NAMES
        ]
        return res["overlay_image"], summary_md, pd.DataFrame(mvc_rows), pd.DataFrame(mech_rows)

    with gr.Blocks(title="YOHO v1.0 — Pure-ONNX Musculoskeletal Grasp Mechanics") as demo:
        gr.Markdown(
            """
            # YOHO (You Only Hold Once) v1.0 — Pure-ONNX Musculoskeletal Grasp Mechanics
            **100% Pure-ONNX Runtime · Zero PyTorch required.** Solves **23-DoF × 39-Muscle MyoHand static equilibrium** (`%MVC`), Newtonian overturning torque (`N·m`), Rohmert endurance, and exact device mass discomfort thresholds (`g`) from a single photo.
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                in_img = gr.Image(type="pil", label="Upload Grasp Photo (1 or 2 Hands)")
                with gr.Row():
                    in_mass = gr.Slider(60, 650, value=200, step=5, label="Device Mass (g) — drag to test discomfort onset")
                    in_shift = gr.Slider(-0.22, 0.22, value=0.0, step=0.01, label="Hardware CoM Shift (-Bottom / +Top)")
                in_pitch = gr.Slider(-75, 90, value=55, step=5, label="3D Gravity Pitch (deg: +15 Flat / +55 Seated / +90 Upright / -65 Lying Overhead)")
                in_mode = gr.Radio(choices=MODE_CHOICES, value="ensemble", label="Solver Mode")
                in_weight = gr.Slider(0.0, 1.0, value=0.55, step=0.05, label="Neural SimCC Weight")
                with gr.Row():
                    chk_dual = gr.Checkbox(value=True, label="Dual-Hand (42 Joints)")
                    chk_flip = gr.Checkbox(value=False, label="Mirror Image")
                btn_eval = gr.Button("Solve Musculoskeletal Mechanics", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(type="pil", label="21 / 42-Joint SimCC Strain & CoM Torque Overlay")
                out_md = gr.Markdown()
                out_mvc = gr.Dataframe(label="MyoHand 39-Muscle Recruitment (%MVC)", interactive=False)
                out_mech = gr.Dataframe(label="Newtonian Mechanics & Mass Budget", interactive=False)

        btn_eval.click(
            fn=run_single,
            inputs=[in_img, in_mass, in_shift, in_pitch, chk_dual, chk_flip, in_mode, in_weight],
            outputs=[out_img, out_md, out_mvc, out_mech],
        )
    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch YOHO v1.0 Pure-ONNX / Safetensors Musculoskeletal Grasp Evaluator")
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_BIOMECH_ONNX_REL))
    p.add_argument("--det-checkpoint", type=str, default=None)
    p.add_argument("--calibrator", type=str, default=None)
    p.add_argument("--skip-hash-check", action="store_true", help="Skip SHA-256 verification for custom locally retrained weights")
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    verify = not args.skip_hash_check
    ckpt_path = ensure_checkpoint(args.checkpoint, verify_sha256=verify)
    predictor = GraspErgonomicsPredictor(
        ckpt_path,
        det_checkpoint_path=args.det_checkpoint,
        calibrator_path=args.calibrator,
        verify_sha256=verify,
    )
    app = build_gradio_demo(predictor)
    app.launch(server_port=args.port, share=args.share)
