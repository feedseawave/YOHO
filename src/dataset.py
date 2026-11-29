"""FreiHAND dataset loader (YOHO v0.3) with Synthetic Portrait/Landscape Phone Occlusion & CoM Torque Ground Truth.

Key features:
1. Synthetic Handheld Device / Smartphone Occlusion (`phone_prob=0.65`):
   - Renders realistic rotated rounded-rectangle smartphones (65% portrait + 35% landscape,
     dark screen-off with glare, lit UI screens, matte/metallic backs, thin bezels, soft shadows)
     over the occluded palm while preserving visible thumb/fingertip wrap around the edges.
   - Deliberately randomizes portrait vertical overhang and landscape lateral cantilever offset,
     generating exact physical `com_balance` (0-10) labels and updating overall comfort accordingly.
2. Wide multi-scale framing (`scale 0.50 - 0.84` for phone samples) and +-55 deg rotation.
3. Native Left/Right hand symmetry via 50% horizontal flip (updates 2D x and 3D -x cleanly).
4. Leakage-free contiguous 250-pose block split across Train (80%) / Val (10%) / Test (10%).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

from .ergonomics import evaluate_hand_ergonomics, normalize_hand_3d
from .phone_aug import apply_synthetic_phone_occlusion


FREIHAND_NUM_UNIQUE_POSES = 32560
FREIHAND_IMG_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def project_3d_to_2d(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (21, 3) camera-frame 3D coordinates to (21, 2) pixel coordinates."""
    pts = np.asarray(xyz, dtype=np.float64)
    cam = np.asarray(K, dtype=np.float64)
    uvw = pts @ cam.T
    z = np.clip(uvw[:, 2:3], 1e-6, None)
    uv = uvw[:, :2] / z
    return uv.astype(np.float32)


def build_or_load_ergonomics_cache(
    data_root: str | Path,
    cache_path: Optional[str | Path] = None,
) -> Dict[str, np.ndarray]:
    """Compute (or load cached) biomechanical 0-10 labels (6 scores) for all 32,560 FreiHAND poses."""
    data_root = Path(data_root)
    if cache_path is None:
        cache_path = data_root / "freihand_ergonomics_0_10_v3_cache.npz"
    else:
        cache_path = Path(cache_path)

    if cache_path.exists():
        loaded = np.load(cache_path)
        if "scores" in loaded and loaded["scores"].shape[1] == 6:
            return {k: loaded[k] for k in loaded.files}

    xyz_file = data_root / "training_xyz.json"
    k_file = data_root / "training_K.json"
    if not xyz_file.exists() or not k_file.exists():
        raise FileNotFoundError(
            f"Could not find training_xyz.json / training_K.json under {data_root}. "
            "Please unzip FreiHAND_pub_v2.zip into this directory first."
        )

    print(f"[Dataset] Loading {xyz_file} and computing YOHO v0.3 0-10 biomechanical labels...")
    with open(xyz_file, "r", encoding="utf-8") as f:
        xyz_list = json.load(f)
    with open(k_file, "r", encoding="utf-8") as f:
        k_list = json.load(f)

    n = len(xyz_list)
    scores = np.zeros((n, 6), dtype=np.float32)       # [overall, thumb, finger, splay, arch, com_balance]
    joint_strain = np.zeros((n, 21), dtype=np.float32)
    joints_3d_norm = np.zeros((n, 21, 3), dtype=np.float32)
    joints_2d_px = np.zeros((n, 21, 2), dtype=np.float32)

    for i in tqdm(range(n), desc="Computing YOHO v0.3 0-10 ergonomics labels"):
        xyz = np.asarray(xyz_list[i], dtype=np.float32)
        K = np.asarray(k_list[i], dtype=np.float32)
        ev = evaluate_hand_ergonomics(xyz, handedness="right", com_balance=None)
        scores[i] = ev.as_score_vector()
        joint_strain[i] = ev.joint_strain
        joints_3d_norm[i] = normalize_hand_3d(xyz)
        joints_2d_px[i] = project_3d_to_2d(xyz, K)

    cache = {
        "scores": scores,
        "joint_strain": joint_strain,
        "joints_3d_norm": joints_3d_norm,
        "joints_2d_px": joints_2d_px,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cache)
    print(
        f"[Dataset] Cached {n} poses to {cache_path} | "
        f"Bare-hand Overall 0-10 mean={scores[:, 0].mean():.2f}, std={scores[:, 0].std():.2f}"
    )
    return cache


def _resolve_rgb_dir_and_format(data_root: Path) -> Tuple[Path, int]:
    rgb_dir = data_root / "training" / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"Expected FreiHAND images under {rgb_dir}")
    for width in (8, 6, 7):
        if (rgb_dir / f"{0:0{width}d}.jpg").exists():
            return rgb_dir, width
    jpgs = sorted(rgb_dir.glob("*.jpg"))
    if not jpgs:
        raise FileNotFoundError(f"No .jpg images found in {rgb_dir}")
    return rgb_dir, len(jpgs[0].stem)


def _apply_geometry_aug(
    img_np: np.ndarray,
    uv_px: np.ndarray,
    xyz_norm: np.ndarray,
    max_rot_deg: float = 20.0,
    scale_range: Tuple[float, float] = (0.58, 1.12),
    shift_frac: float = 0.12,
    allow_hflip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geometry-consistent affine + optional left/right horizontal flip augmentation."""
    h, w = img_np.shape[:2]

    # 50% horizontal flip -> native Left & Right hand symmetry!
    if allow_hflip and np.random.random() < 0.5:
        img_np = np.ascontiguousarray(img_np[:, ::-1, :])
        uv_px = uv_px.copy()
        uv_px[:, 0] = (w - 1.0) - uv_px[:, 0]
        xyz_norm = xyz_norm.copy()
        xyz_norm[:, 0] = -xyz_norm[:, 0]

    angle_deg = float(np.random.uniform(-max_rot_deg, max_rot_deg))
    scale = float(np.random.uniform(scale_range[0], scale_range[1]))
    tx = float(np.random.uniform(-shift_frac, shift_frac)) * w
    ty = float(np.random.uniform(-shift_frac, shift_frac)) * h

    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    warped = cv2.warpAffine(
        img_np, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    ones = np.ones((uv_px.shape[0], 1), dtype=np.float32)
    uv_aug = (np.concatenate([uv_px, ones], axis=1) @ M.T).astype(np.float32)

    rad = math.radians(-angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    xyz_aug = (xyz_norm @ rz.T).astype(np.float32)
    return warped, uv_aug, xyz_aug


class FreiHANDErgonomicsDataset(Dataset):
    """FreiHAND YOHO v0.3 Dataset with Synthetic Smartphone Occlusion, CoM Torque, & L/R Symmetry."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        img_size: int = 224,
        bg_versions: Tuple[int, ...] = (0, 1, 2, 3),
        block_size: int = 250,
        phone_prob: float = 0.60,
        eval_phone_prob: float = 0.50,
        max_samples: Optional[int] = None,
        cache_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size
        self.phone_prob = phone_prob if split == "train" else eval_phone_prob

        self.rgb_dir, self.pad_width = _resolve_rgb_dir_and_format(self.data_root)
        cache = build_or_load_ergonomics_cache(self.data_root, cache_path=cache_path)

        self.scores = cache["scores"]
        self.joint_strain = cache["joint_strain"]
        self.joints_3d_norm = cache["joints_3d_norm"]
        self.joints_2d_px = cache["joints_2d_px"]

        num_unique = len(self.scores)
        pose_ids: List[int] = []
        for pid in range(num_unique):
            bucket = (pid // block_size) % 10
            if split == "train" and bucket < 8:
                pose_ids.append(pid)
            elif split == "val" and bucket == 8:
                pose_ids.append(pid)
            elif split == "test" and bucket == 9:
                pose_ids.append(pid)

        effective_versions = bg_versions if split == "train" else (bg_versions[0],)
        self.samples: List[Tuple[int, int]] = []
        for v in effective_versions:
            offset = v * num_unique
            for pid in pose_ids:
                img_id = offset + pid
                if (self.rgb_dir / f"{img_id:0{self.pad_width}d}.jpg").exists():
                    self.samples.append((img_id, pid))

        if max_samples is not None and len(self.samples) > max_samples:
            step = max(1, len(self.samples) // max_samples)
            self.samples = self.samples[::step][:max_samples]

        self.color_aug = transforms.Compose([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
        ])
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        img_id, pid = self.samples[index]
        img_path = self.rgb_dir / f"{img_id:0{self.pad_width}d}.jpg"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        uv_px = self.joints_2d_px[pid].copy()
        xyz_norm = self.joints_3d_norm[pid].copy()
        scores = self.scores[pid].copy()        # (6,)
        strain = self.joint_strain[pid].copy()  # (21,)

        if orig_h != self.img_size or orig_w != self.img_size:
            img_rgb = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            uv_px[:, 0] *= self.img_size / float(orig_w)
            uv_px[:, 1] *= self.img_size / float(orig_h)

        # Deterministic RNG for val/test so evaluation is 100% reproducible!
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(100000 + pid)
        use_phone = float(rng.random()) < self.phone_prob

        if self.split == "train":
            # Wider rotation (+/-55 deg) in v0.3 so tilted landscape hands & portrait hands both align!
            scale_rng = (0.50, 0.84) if use_phone else (0.72, 1.12)
            shift_f = 0.14 if use_phone else 0.08
            max_rot = 55.0 if use_phone else 35.0
            img_rgb, uv_px, xyz_norm = _apply_geometry_aug(
                img_rgb, uv_px, xyz_norm,
                max_rot_deg=max_rot, scale_range=scale_rng, shift_frac=shift_f, allow_hflip=True,
            )
            if use_phone:
                if rng.random() < 0.55:
                    dy = float(rng.uniform(0.04, 0.20)) * self.img_size
                    dx = float(rng.uniform(-0.12, 0.12)) * self.img_size
                    M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                    img_rgb = cv2.warpAffine(img_rgb, M_shift, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT_101)
                    uv_px[:, 0] += dx
                    uv_px[:, 1] += dy
        elif use_phone:
            # Fixed deterministic 0.72x zoom-out + slight downward shift for val/test phone benchmark
            M_val = cv2.getRotationMatrix2D((self.img_size * 0.5, self.img_size * 0.5), 0.0, 0.72)
            M_val[1, 2] += self.img_size * 0.12
            img_rgb = cv2.warpAffine(img_rgb, M_val, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT_101)
            ones = np.ones((uv_px.shape[0], 1), dtype=np.float32)
            uv_px = (np.concatenate([uv_px, ones], axis=1) @ M_val.T).astype(np.float32)

        has_com_label = 0.0
        if use_phone:
            img_rgb, scores, strain, _ = apply_synthetic_phone_occlusion(
                img_rgb, uv_px, scores, strain, rng=rng
            )
            has_com_label = 1.0

        if self.split == "train":
            pil_img = self.color_aug(Image.fromarray(img_rgb))
        else:
            pil_img = Image.fromarray(img_rgb)

        img_tensor = self.to_tensor(pil_img)
        uv_norm = np.clip(uv_px / float(self.img_size), 0.0, 1.0).astype(np.float32)

        return {
            "image": img_tensor,
            "scores": torch.from_numpy(scores),                       # (6,) in [0, 10]
            "has_com_label": torch.tensor(has_com_label, dtype=torch.float32),
            "joint_strain": torch.from_numpy(strain),                 # (21,) in [0, 1]
            "joints_3d": torch.from_numpy(xyz_norm),                  # (21, 3)
            "joints_2d": torch.from_numpy(uv_norm),                   # (21, 2) in [0, 1]
            "pose_id": torch.tensor(pid, dtype=torch.long),
        }
