"""FreiHAND dataset loader (YOHO v0.4) with 3D-Perspective Phone Occlusion, Wide Framing & Hard Negatives.

Key v0.4 upgrades:
1. Wild-Photo-Grade Synthetic Smartphone Occlusion (`phone_prob=0.65`):
   - 4 realistic styles (dark glass, bright white/light App UI, dark media UI, matte back w/ cameras)
   - 3D perspective homography (`cv2.warpPerspective`) + portrait (65%) & landscape (35%) CoM torque labels.
2. Wide Translation & Scale Robustness (`shift 0.22`, `scale 0.38-0.90`, `rot +-65 deg`) tailored to
   YOHO v0.4's translation-equivariant Spatial FPN + DSNT 2D heatmap keypoint head.
3. Native Hard Negative Sampling (`neg_prob=0.12`): standalone phones without hands, blurred backgrounds,
   and off-frame visibility filtering (`visible_joints < 8` -> `hand_presence = 0.0`) so YOHO v0.4 learns
   to cleanly reject non-hand images instead of hallucinating skeletons.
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
from .phone_aug import apply_synthetic_phone_occlusion, synthesize_hard_negative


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
    """Compute (or load cached) YOHO v0.4 biomechanical 0-10 labels for all 32,560 FreiHAND poses."""
    data_root = Path(data_root)
    if cache_path is None:
        cache_path = data_root / "freihand_ergonomics_0_10_v4_cache.npz"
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

    print(f"[Dataset] Loading {xyz_file} and computing YOHO v0.4 0-10 biomechanical labels...")
    with open(xyz_file, "r", encoding="utf-8") as f:
        xyz_list = json.load(f)
    with open(k_file, "r", encoding="utf-8") as f:
        k_list = json.load(f)

    n = len(xyz_list)
    scores = np.zeros((n, 6), dtype=np.float32)       # [overall, thumb, finger, splay, arch, com_balance]
    joint_strain = np.zeros((n, 21), dtype=np.float32)
    joints_3d_norm = np.zeros((n, 21, 3), dtype=np.float32)
    joints_2d_px = np.zeros((n, 21, 2), dtype=np.float32)

    for i in tqdm(range(n), desc="Computing YOHO v0.4 0-10 ergonomics labels"):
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
    rng: np.random.Generator,
    max_rot_deg: float = 45.0,
    scale_range: Tuple[float, float] = (0.42, 1.05),
    shift_frac: float = 0.20,
    allow_hflip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geometry-consistent affine + optional left/right horizontal flip augmentation."""
    h, w = img_np.shape[:2]

    if allow_hflip and float(rng.random()) < 0.5:
        img_np = np.ascontiguousarray(img_np[:, ::-1, :])
        uv_px = uv_px.copy()
        uv_px[:, 0] = (w - 1.0) - uv_px[:, 0]
        xyz_norm = xyz_norm.copy()
        xyz_norm[:, 0] = -xyz_norm[:, 0]

    angle_deg = float(rng.uniform(-max_rot_deg, max_rot_deg))
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    tx = float(rng.uniform(-shift_frac, shift_frac)) * w
    ty = float(rng.uniform(-shift_frac, shift_frac)) * h

    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    border = cv2.BORDER_REFLECT_101 if float(rng.random()) < 0.7 else cv2.BORDER_REPLICATE
    warped = cv2.warpAffine(img_np, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)

    ones = np.ones((uv_px.shape[0], 1), dtype=np.float32)
    uv_aug = (np.concatenate([uv_px, ones], axis=1) @ M.T).astype(np.float32)

    rad = math.radians(-angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    xyz_aug = (xyz_norm @ rz.T).astype(np.float32)
    return warped, uv_aug, xyz_aug


def _apply_wild_camera_aug(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle real-world camera artifacts (directional vignette + JPEG compression)."""
    out = img_rgb
    if float(rng.random()) < 0.25:
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = float(rng.uniform(0.25, 0.75)) * w
        cy = float(rng.uniform(0.25, 0.75)) * h
        dist2 = ((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2
        strength = float(rng.uniform(0.18, 0.48))
        vig = np.clip(1.0 - strength * dist2, 0.45, 1.0)[..., None]
        out = np.clip(out.astype(np.float32) * vig, 0.0, 255.0).astype(np.uint8)
    if float(rng.random()) < 0.20:
        quality = int(rng.integers(50, 90))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out


class FreiHANDErgonomicsDataset(Dataset):
    """FreiHAND YOHO v0.4 Dataset with 3D-Perspective Phone Occlusion, Wide Framing & Hard Negatives."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        img_size: int = 224,
        bg_versions: Tuple[int, ...] = (0, 1, 2, 3),
        block_size: int = 250,
        phone_prob: float = 0.65,
        eval_phone_prob: float = 0.55,
        neg_prob: float = 0.12,
        eval_neg_prob: float = 0.10,
        max_samples: Optional[int] = None,
        cache_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size
        self.phone_prob = phone_prob if split == "train" else eval_phone_prob
        self.neg_prob = neg_prob if split == "train" else eval_neg_prob

        self.rgb_dir, self.pad_width = _resolve_rgb_dir_and_format(self.data_root)
        cand_mask = self.rgb_dir.parent / "mask"
        self.mask_dir: Optional[Path] = cand_mask if cand_mask.exists() else None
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
            transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.22, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.3))], p=0.22),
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

        # Deterministic RNG for val/test so evaluation is 100% reproducible
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(200000 + pid)

        # 1. Hard negative branch (sharp real-photo hand-free backgrounds + standalone phones -> hand_presence = 0.0)
        if float(rng.random()) < self.neg_prob:
            hand_mask = None
            if self.mask_dir is not None:
                mp = self.mask_dir / f"{pid:0{self.pad_width}d}.jpg"
                if mp.exists():
                    m_gray = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m_gray is not None:
                        if m_gray.shape[:2] != (self.img_size, self.img_size):
                            m_gray = cv2.resize(m_gray, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
                        hand_mask = m_gray
            neg_rgb = synthesize_hard_negative(img_rgb, rng=rng, uv_px=uv_px, hand_mask=hand_mask)
            if self.split == "train":
                neg_rgb = _apply_wild_camera_aug(neg_rgb, rng)
                pil_img = self.color_aug(Image.fromarray(neg_rgb))
            else:
                pil_img = Image.fromarray(neg_rgb)
            return {
                "image": self.to_tensor(pil_img),
                "scores": torch.zeros(6, dtype=torch.float32),
                "has_com_label": torch.tensor(0.0, dtype=torch.float32),
                "hand_presence": torch.tensor(0.0, dtype=torch.float32),
                "joint_strain": torch.zeros(21, dtype=torch.float32),
                "joints_3d": torch.zeros((21, 3), dtype=torch.float32),
                "joints_2d": torch.full((21, 2), 0.5, dtype=torch.float32),
                "pose_id": torch.tensor(pid, dtype=torch.long),
            }

        # 2. Positive grasp branch (bare hand or synthetic 3D-perspective phone occlusion)
        use_phone = float(rng.random()) < self.phone_prob
        if self.split == "train":
            scale_rng = (0.38, 0.90) if use_phone else (0.45, 1.05)
            shift_f = 0.22 if use_phone else 0.18
            max_rot = 65.0 if use_phone else 45.0
            img_rgb, uv_px, xyz_norm = _apply_geometry_aug(
                img_rgb, uv_px, xyz_norm, rng=rng,
                max_rot_deg=max_rot, scale_range=scale_rng, shift_frac=shift_f, allow_hflip=True,
            )
            if use_phone and float(rng.random()) < 0.45:
                dy = float(rng.uniform(0.03, 0.16)) * self.img_size
                dx = float(rng.uniform(-0.10, 0.10)) * self.img_size
                M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
                img_rgb = cv2.warpAffine(
                    img_rgb, M_shift, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT_101
                )
                uv_px[:, 0] += dx
                uv_px[:, 1] += dy
        elif use_phone:
            # Deterministic varied framing on val/test to measure true off-center/tilted robustness
            val_rot = float(rng.uniform(-25.0, 25.0))
            val_scale = float(rng.uniform(0.56, 0.80))
            val_tx = float(rng.uniform(-0.12, 0.12)) * self.img_size
            val_ty = float(rng.uniform(-0.04, 0.16)) * self.img_size
            M_val = cv2.getRotationMatrix2D((self.img_size * 0.5, self.img_size * 0.5), val_rot, val_scale)
            M_val[0, 2] += val_tx
            M_val[1, 2] += val_ty
            img_rgb = cv2.warpAffine(
                img_rgb, M_val, (self.img_size, self.img_size), borderMode=cv2.BORDER_REFLECT_101
            )
            ones = np.ones((uv_px.shape[0], 1), dtype=np.float32)
            uv_px = (np.concatenate([uv_px, ones], axis=1) @ M_val.T).astype(np.float32)
            rad = math.radians(-val_rot)
            c, s = math.cos(rad), math.sin(rad)
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            xyz_norm = (xyz_norm @ rz.T).astype(np.float32)

        # Visibility check: if heavy shift/zoom pushed almost the entire hand out of frame, mark negative
        in_x = (uv_px[:, 0] >= 0.0) & (uv_px[:, 0] <= float(self.img_size))
        in_y = (uv_px[:, 1] >= 0.0) & (uv_px[:, 1] <= float(self.img_size))
        visible_count = int(np.sum(in_x & in_y))
        hand_presence = 1.0 if visible_count >= 8 else 0.0

        has_com_label = 0.0
        if use_phone and hand_presence > 0.5:
            img_rgb, scores, strain, _ = apply_synthetic_phone_occlusion(
                img_rgb, uv_px, scores, strain, rng=rng
            )
            has_com_label = 1.0

        if self.split == "train":
            img_rgb = _apply_wild_camera_aug(img_rgb, rng)
            pil_img = self.color_aug(Image.fromarray(img_rgb))
        else:
            pil_img = Image.fromarray(img_rgb)

        img_tensor = self.to_tensor(pil_img)
        uv_norm = np.clip(uv_px / float(self.img_size), 0.0, 1.0).astype(np.float32)

        return {
            "image": img_tensor,
            "scores": torch.from_numpy(scores),                       # (6,) in [0, 10]
            "has_com_label": torch.tensor(has_com_label, dtype=torch.float32),
            "hand_presence": torch.tensor(hand_presence, dtype=torch.float32),
            "joint_strain": torch.from_numpy(strain),                 # (21,) in [0, 1]
            "joints_3d": torch.from_numpy(xyz_norm),                  # (21, 3)
            "joints_2d": torch.from_numpy(uv_norm),                   # (21, 2) in [0, 1]
            "pose_id": torch.tensor(pid, dtype=torch.long),
        }
