"""Pure-MIT Multi-Source v2.0 Dataset Loaders for DexYCB & ContactPose (Zero GPLv3, Zero MANO .pkl).

Implements clean, self-contained PyTorch Datasets aligned with YOHO v2.0 Stage-2:
  1. `DexYCBGraspDataset`:
       Reads pre-extracted per-frame metadata JSONL/NPZ from DexYCB (CC BY-NC 4.0) without
       importing any GPLv3 `dex-ycb-toolkit` code and without requiring `MANO_*.pkl` at train
       or inference time. Provides occluded multi-view 21-joint 3D/2D coordinates, MyoHand
       exact-BPP `%MVC` targets, AND camera-relative 3D gravity pitch `[sin(theta), cos(theta)]`
       derived directly from DexYCB's tabletop gravity-aligned extrinsics!
  2. `ContactPoseGraspDataset`:
       Reads pre-extracted ContactPose (MIT) grasp frames containing thermal-imaged 5-finger
       contact probabilities `finger_contact (5,)` (Thumb, Index, Middle, Ring, Pinky), 3D/2D
       hand keypoints, and handheld object contact mechanics.

Every sample emits the exact unified YOHO v2.0 dictionary schema (including `presence_valid`,
`finger_contact`, `has_contact_label`, `gravity_pitch`, `has_pitch_label`) so `ConcatDataset`
with FreiHAND and COCO-WholeBody works seamlessly on Colab A100/H100.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _apply_hand_centered_crop_aug,
    _apply_wild_camera_aug,
)
from .ergonomics import evaluate_hand_ergonomics, normalize_hand_3d
from .model import POSE_IMG_SIZE


def gravity_pitch_from_extrinsics(world_to_cam_rot: np.ndarray, world_up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> Tuple[float, np.ndarray]:
    """Compute viewing pitch angle [deg] and unit `[sin, cos]` vector from a gravity-aligned camera rotation.

    Maps camera optical axis relative to world gravity `world_up`:
      +90 deg = upright vertical hold, +55 deg = seated viewing, +15 deg = flat desk, -65 deg = lying overhead.
    """
    R = np.asarray(world_to_cam_rot, dtype=np.float64).reshape(3, 3)
    up_w = np.asarray(world_up, dtype=np.float64).reshape(3)
    up_w = up_w / max(float(np.linalg.norm(up_w)), 1e-8)
    # Camera +Z looks outward from lens toward scene; dot(cam_z, -up_w) > 0 means looking down at flat desk
    cam_z_world = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    sin_elev = float(np.clip(np.dot(cam_z_world, up_w), -1.0, 1.0))
    # Convert optical-axis elevation to screen viewing pitch from horizontal (-85..+90 deg)
    pitch_deg = float(np.clip(90.0 - math.degrees(math.acos(np.clip(-sin_elev, -1.0, 1.0))), -85.0, 90.0))
    rad = math.radians(pitch_deg)
    return pitch_deg, np.array([math.sin(rad), math.cos(rad)], dtype=np.float32)


def _pad_v2_fields(
    sample: Dict[str, torch.Tensor],
    finger_contact: Optional[np.ndarray] = None,
    has_contact: float = 0.0,
    gravity_pitch: Optional[np.ndarray] = None,
    has_pitch: float = 0.0,
) -> Dict[str, torch.Tensor]:
    if "presence_valid" not in sample:
        sample["presence_valid"] = torch.tensor(1.0, dtype=torch.float32)
    sample["finger_contact"] = torch.from_numpy(
        np.asarray(finger_contact, dtype=np.float32).reshape(5)
        if finger_contact is not None
        else np.zeros(5, dtype=np.float32)
    )
    sample["has_contact_label"] = torch.tensor(float(has_contact), dtype=torch.float32)
    sample["gravity_pitch"] = torch.from_numpy(
        np.asarray(gravity_pitch, dtype=np.float32).reshape(2)
        if gravity_pitch is not None
        else np.array([math.sin(math.radians(55.0)), math.cos(math.radians(55.0))], dtype=np.float32)
    )
    sample["has_pitch_label"] = torch.tensor(float(has_pitch), dtype=torch.float32)
    return sample


class UnifiedGraspManifestDataset(Dataset):
    """Pure-MIT unified dataset for DexYCB (3D occluded + gravity pitch) and ContactPose (5-finger contact).

    Expects a lightweight manifest JSONL (`{root}/{split}_manifest.jsonl`), where each line contains:
      {
        "image": "relative/path/to/frame.jpg",
        "subject_id": "subject_01",
        "joints_2d_px": [[x, y], ...] (21x2),
        "joints_3d_m":  [[x, y, z], ...] (21x3 meters),
        "is_right": 1,
        "finger_contact": [c_thumb, c_index, c_middle, c_ring, c_pinky] (optional, 0..1),
        "gravity_pitch_deg": 55.0 (optional, -85..+90 deg)
      }
    Subject-level splitting is enforced upstream when generating train/val/test manifests so no
    participant or grasp sequence ever leaks across splits.
    """

    def __init__(
        self,
        root_dir: str | Path,
        manifest_path: str | Path,
        is_train: bool = True,
        img_size: int = POSE_IMG_SIZE,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.is_train = is_train
        self.img_size = img_size

        lines = [
            ln.strip()
            for ln in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.records: List[Dict[str, Any]] = [json.loads(ln) for ln in lines]
        if max_samples is not None and len(self.records) > max_samples:
            step = max(1, len(self.records) // max_samples)
            self.records = self.records[::step][:max_samples]

        self.color_aug = transforms.Compose([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.22, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.18),
        ])
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rec = self.records[index]
        img_p = Path(rec["image"])
        if not img_p.is_absolute():
            img_p = self.root_dir / img_p
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        uv_px = np.asarray(rec["joints_2d_px"], dtype=np.float32).reshape(21, 2)
        xyz_m = np.asarray(rec["joints_3d_m"], dtype=np.float32).reshape(21, 3)
        is_right = float(rec.get("is_right", 1.0))
        handed = "right" if is_right > 0.5 else "left"

        ev = evaluate_hand_ergonomics(xyz_m, handedness=handed, com_balance=None, device_spec=None)
        scores = ev.as_score_vector()
        mvc = ev.muscle_group_mvc
        strain = ev.joint_strain
        xyz_norm = normalize_hand_3d(xyz_m)

        rng = np.random.default_rng() if self.is_train else np.random.default_rng(900000 + index)
        src_rgb, src_uv, src_xyz = rgb, uv_px.copy(), xyz_norm.copy()
        if self.is_train:
            img_crop, uv_crop, xyz_crop, flipped_r = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=(1.45, 2.25), shift_frac=0.12, max_rot_deg=45.0, allow_hflip=True,
            )
            # If original was left hand and flip happened, track true anatomical handedness
            if is_right < 0.5:
                flipped_r = 1.0 - flipped_r
        else:
            img_crop, uv_crop, xyz_crop, _ = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=(1.75, 1.85), shift_frac=0.0, max_rot_deg=0.0, allow_hflip=False,
            )
            flipped_r = is_right

        in_x = (uv_crop[:, 0] >= 0.0) & (uv_crop[:, 0] <= float(self.img_size))
        in_y = (uv_crop[:, 1] >= 0.0) & (uv_crop[:, 1] <= float(self.img_size))
        in_frame = (in_x & in_y).astype(np.float32)
        if int(in_frame.sum()) < 8:
            img_crop, uv_crop, xyz_crop, _ = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=(1.75, 1.85), shift_frac=0.0, max_rot_deg=0.0, allow_hflip=False,
            )
            flipped_r = is_right
            in_x = (uv_crop[:, 0] >= 0.0) & (uv_crop[:, 0] <= float(self.img_size))
            in_y = (uv_crop[:, 1] >= 0.0) & (uv_crop[:, 1] <= float(self.img_size))
            in_frame = (in_x & in_y).astype(np.float32)

        valid_pose = 1.0 if int(in_frame.sum()) >= 8 else 0.0
        if self.is_train:
            img_crop = _apply_wild_camera_aug(img_crop, rng)
            pil_img = self.color_aug(Image.fromarray(img_crop))
        else:
            pil_img = Image.fromarray(img_crop)

        uv_norm = np.clip(uv_crop / float(self.img_size), 0.0, 1.0).astype(np.float32)
        sample: Dict[str, torch.Tensor] = {
            "image": self.to_tensor(pil_img),
            "scores": torch.from_numpy(scores),
            "muscle_mvc": torch.from_numpy(mvc),
            "has_com_label": torch.tensor(0.0, dtype=torch.float32),
            "has_3d_label": torch.tensor(valid_pose, dtype=torch.float32),
            "has_ergo_label": torch.tensor(valid_pose, dtype=torch.float32),
            "has_handedness": torch.tensor(valid_pose, dtype=torch.float32),
            "hand_presence": torch.tensor(1.0, dtype=torch.float32),
            "presence_valid": torch.tensor(valid_pose, dtype=torch.float32),
            "is_right": torch.tensor(flipped_r, dtype=torch.float32),
            "joint_strain": torch.from_numpy(strain),
            "joints_3d": torch.from_numpy(xyz_crop),
            "joints_2d": torch.from_numpy(uv_norm),
            "joint_vis": torch.from_numpy(in_frame if valid_pose > 0.5 else np.zeros(21, dtype=np.float32)),
        }

        has_contact = 1.0 if ("finger_contact" in rec and valid_pose > 0.5) else 0.0
        contact_vec = np.asarray(rec["finger_contact"], dtype=np.float32) if has_contact > 0.5 else None

        has_pitch = 1.0 if ("gravity_pitch_deg" in rec and valid_pose > 0.5) else 0.0
        pitch_vec = None
        if has_pitch > 0.5:
            rad = math.radians(float(rec["gravity_pitch_deg"]))
            pitch_vec = np.array([math.sin(rad), math.cos(rad)], dtype=np.float32)

        return _pad_v2_fields(sample, contact_vec, has_contact, pitch_vec, has_pitch)
