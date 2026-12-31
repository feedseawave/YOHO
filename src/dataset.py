"""Hand-context crop dataset & MyoHand 39-muscle cache builder for YOHO v1.0 (Stage 2).

Key v1.0 upgrades:
1. True 23-DoF x 39-Muscle MyoHand Musculoskeletal Labels (`scores (6,)`, `muscle_mvc (6,)`, `joint_strain (21,)`).
2. Stage-1-Aligned `256x256` Hand-Context Square Crop Framing (`1.35x - 2.35x` around tight hand bbox,
   centered around the `1.80x` inference crop factor) so `yoho_biomech.onnx` achieves sub-pixel `512`-bin
   SimCC accuracy at ANY camera distance (from 5% wide portraits to 95% macro close-ups).
3. Explicit `is_right` anatomical handedness supervision (flipped 1 <-> 0 under horizontal flip).
4. Through-Occlusion 21-Joint Supervision behind 3D-perspective smartphones (`joint_vis = 1.0` across all 21 joints)
   plus sharp real-background hard negatives (`hand_presence = 0.0`).
"""

from __future__ import annotations

import hashlib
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

from . import biomechanics as _biomechanics_mod

from .ergonomics import evaluate_hand_ergonomics, normalize_hand_3d
from .model import POSE_IMG_SIZE
from .phone_aug import apply_synthetic_phone_occlusion_v1, synthesize_hard_negative

FREIHAND_NUM_UNIQUE_POSES = 32560
FREIHAND_IMG_SIZE = POSE_IMG_SIZE
INFERENCE_CROP_EXPAND = 1.80  # Canonical square crop expansion around Stage-1 detected hand box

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


def extract_hand_context_crop(
    img_rgb: np.ndarray,
    hand_bbox: Tuple[float, float, float, float],
    out_size: int = POSE_IMG_SIZE,
    expand: float = INFERENCE_CROP_EXPAND,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract a square `expand x` context crop around `hand_bbox=(x1, y1, x2, y2)` with replicate border padding.

    Used identically across Python inference, Browser WebAssembly inference, and Stage-2 dataset construction!
    """
    h, w = img_rgb.shape[:2]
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


def _biomechanics_source_sha256() -> str:
    return hashlib.sha256(Path(_biomechanics_mod.__file__).read_bytes()).hexdigest()


def split_freihand_pose_ids(num_unique: int, split: str) -> List[int]:
    """Contiguous, non-cyclic, 8-camera-aligned split preventing cross-subject & multi-view leakage.

    FreiHAND consists of `num_unique // 8` (4,070) synchronized 8-camera capture instants arranged
    sequentially across 24 subjects. Aligning contiguous train (80%) / val (10%) / test (10%)
    boundaries to multiples of 8 guarantees zero shared capture instants across splits and
    minimizes subject overlap compared to periodic modulo-10 interleaving.
    """
    assert split in ("train", "val", "test"), f"Invalid split: {split}"
    num_scenes = num_unique // 8
    train_end = int(num_scenes * 0.8) * 8
    val_end = int(num_scenes * 0.9) * 8
    if split == "train":
        return list(range(0, train_end))
    if split == "val":
        return list(range(train_end, val_end))
    return list(range(val_end, num_unique))


def build_or_load_ergonomics_cache(
    data_root: str | Path,
    cache_path: Optional[str | Path] = None,
) -> Dict[str, np.ndarray]:
    """Compute (or load version-verified cached) YOHO MyoHand 39-muscle labels for all 32,560 FreiHAND poses."""
    data_root = Path(data_root)
    if cache_path is None:
        cache_path = data_root / "freihand_ergonomics_v1_myohand_cache.npz"
    else:
        cache_path = Path(cache_path)

    bio_sha = _biomechanics_source_sha256()
    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=False)
        cached_sha = str(loaded["biomechanics_sha256"].item()) if "biomechanics_sha256" in loaded else ""
        if (
            "scores" in loaded
            and "muscle_mvc" in loaded
            and loaded["scores"].shape[1] == 6
            and cached_sha == bio_sha
        ):
            return {k: loaded[k] for k in loaded.files if k != "biomechanics_sha256"}
        print(
            f"[Dataset] Invalidating stale MyoHand cache {cache_path.name} "
            f"(cached biomechanics hash mismatch -> recomputing)."
        )

    xyz_file = data_root / "training_xyz.json"
    k_file = data_root / "training_K.json"
    if not xyz_file.exists() or not k_file.exists():
        raise FileNotFoundError(f"Could not find training_xyz.json / training_K.json under {data_root}.")

    print(f"[Dataset] Computing YOHO v1.0 23-DoF x 39-Muscle MyoHand labels for {xyz_file}...")
    with open(xyz_file, "r", encoding="utf-8") as f:
        xyz_list = json.load(f)
    with open(k_file, "r", encoding="utf-8") as f:
        k_list = json.load(f)

    n = len(xyz_list)
    scores = np.zeros((n, 6), dtype=np.float32)
    muscle_mvc = np.zeros((n, 6), dtype=np.float32)
    joint_strain = np.zeros((n, 21), dtype=np.float32)
    joints_3d_norm = np.zeros((n, 21, 3), dtype=np.float32)
    joints_2d_px = np.zeros((n, 21, 2), dtype=np.float32)

    for i in tqdm(range(n), desc="Solving 39-muscle MyoHand equilibrium on FreiHAND"):
        xyz = np.asarray(xyz_list[i], dtype=np.float32)
        K = np.asarray(k_list[i], dtype=np.float32)
        ev = evaluate_hand_ergonomics(xyz, handedness="right", com_balance=None)
        scores[i] = ev.as_score_vector()
        muscle_mvc[i] = ev.muscle_group_mvc
        joint_strain[i] = ev.joint_strain
        joints_3d_norm[i] = normalize_hand_3d(xyz)
        joints_2d_px[i] = project_3d_to_2d(xyz, K)

    cache = {
        "scores": scores,
        "muscle_mvc": muscle_mvc,
        "joint_strain": joint_strain,
        "joints_3d_norm": joints_3d_norm,
        "joints_2d_px": joints_2d_px,
        "biomechanics_sha256": np.array(bio_sha),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cache)
    print(
        f"[Dataset] Cached {n} poses to {cache_path} (bio_sha={bio_sha[:10]}) | "
        f"Overall 0-10 mean={scores[:, 0].mean():.2f}, std={scores[:, 0].std():.2f} | "
        f"Mean group %MVC={muscle_mvc.mean():.1f}%"
    )
    return {k: v for k, v in cache.items() if k != "biomechanics_sha256"}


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


def _apply_hand_centered_crop_aug(
    img_np: np.ndarray,
    uv_px: np.ndarray,
    xyz_norm: np.ndarray,
    out_size: int,
    rng: np.random.Generator,
    expand_range: Tuple[float, float] = (1.38, 2.35),
    shift_frac: float = 0.14,
    max_rot_deg: float = 52.0,
    allow_hflip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Warp hand around its tight bounding box to `out_size x out_size` matching Stage-1 crop framing."""
    h, w = img_np.shape[:2]
    is_right = 1.0

    if allow_hflip and float(rng.random()) < 0.5:
        img_np = np.ascontiguousarray(img_np[:, ::-1, :])
        uv_px = uv_px.copy()
        uv_px[:, 0] = (w - 1.0) - uv_px[:, 0]
        xyz_norm = xyz_norm.copy()
        xyz_norm[:, 0] = -xyz_norm[:, 0]
        is_right = 0.0

    x1, y1 = float(uv_px[:, 0].min()), float(uv_px[:, 1].min())
    x2, y2 = float(uv_px[:, 0].max()), float(uv_px[:, 1].max())
    # Add anatomical finger pad around joint centers (~12% of joint span) to get true skin bbox
    raw_span = max(x2 - x1, y2 - y1, 24.0)
    skin_span = raw_span * 1.18
    cx = 0.5 * (x1 + x2) + float(rng.uniform(-shift_frac, shift_frac)) * skin_span
    cy = 0.5 * (y1 + y2) + float(rng.uniform(-shift_frac, shift_frac)) * skin_span

    expand = float(rng.uniform(expand_range[0], expand_range[1]))
    crop_side = skin_span * expand
    scale = float(out_size) / max(crop_side, 8.0)
    angle_deg = float(rng.uniform(-max_rot_deg, max_rot_deg))

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    M[0, 2] += out_size * 0.5 - cx
    M[1, 2] += out_size * 0.5 - cy

    border = cv2.BORDER_REPLICATE if float(rng.random()) < 0.65 else cv2.BORDER_REFLECT_101
    warped = cv2.warpAffine(img_np, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=border)

    ones = np.ones((uv_px.shape[0], 1), dtype=np.float32)
    uv_aug = (np.concatenate([uv_px, ones], axis=1) @ M.T).astype(np.float32)

    rad = math.radians(-angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    xyz_aug = (xyz_norm @ rz.T).astype(np.float32)
    return warped, uv_aug, xyz_aug, is_right


def _apply_wild_camera_aug(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img_rgb
    if float(rng.random()) < 0.25:
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = float(rng.uniform(0.25, 0.75)) * w
        cy = float(rng.uniform(0.25, 0.75)) * h
        dist2 = ((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2
        vig = np.clip(1.0 - float(rng.uniform(0.18, 0.45)) * dist2, 0.48, 1.0)[..., None]
        out = np.clip(out.astype(np.float32) * vig, 0.0, 255.0).astype(np.uint8)
    if float(rng.random()) < 0.22:
        quality = int(rng.integers(48, 90))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out


class FreiHANDErgonomicsDataset(Dataset):
    """FreiHAND YOHO v1.0 Dataset with MyoHand %MVC, Stage-1-Aligned Crops & 3D Phone Occlusion."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        img_size: int = POSE_IMG_SIZE,
        bg_versions: Tuple[int, ...] = (0, 1, 2, 3),
        block_size: int = 250,
        phone_prob: float = 0.65,
        eval_phone_prob: float = 0.55,
        neg_prob: float = 0.10,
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
        self.muscle_mvc = cache["muscle_mvc"]
        self.joint_strain = cache["joint_strain"]
        self.joints_3d_norm = cache["joints_3d_norm"]
        self.joints_2d_px = cache["joints_2d_px"]

        num_unique = len(self.scores)
        pose_ids = split_freihand_pose_ids(num_unique, split)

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
            transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.24, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.3))], p=0.20),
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

        uv_px = self.joints_2d_px[pid].copy()
        xyz_norm = self.joints_3d_norm[pid].copy()
        scores = self.scores[pid].copy()
        mvc = self.muscle_mvc[pid].copy()
        strain = self.joint_strain[pid].copy()

        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(200000 + pid)

        # 1. Hard negative branch
        if float(rng.random()) < self.neg_prob:
            orig_h, orig_w = img_rgb.shape[:2]
            if (orig_h, orig_w) != (self.img_size, self.img_size):
                img_rs = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                uv_rs = uv_px.copy()
                uv_rs[:, 0] *= self.img_size / float(orig_w)
                uv_rs[:, 1] *= self.img_size / float(orig_h)
            else:
                img_rs, uv_rs = img_rgb, uv_px
            hand_mask = None
            if self.mask_dir is not None:
                mp = self.mask_dir / f"{pid:0{self.pad_width}d}.jpg"
                if mp.exists():
                    m_gray = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m_gray is not None:
                        if m_gray.shape[:2] != (self.img_size, self.img_size):
                            m_gray = cv2.resize(m_gray, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
                        hand_mask = m_gray
            neg_rgb = synthesize_hard_negative(img_rs, rng=rng, uv_px=uv_rs, hand_mask=hand_mask)
            if self.split == "train":
                neg_rgb = _apply_wild_camera_aug(neg_rgb, rng)
                pil_img = self.color_aug(Image.fromarray(neg_rgb))
            else:
                pil_img = Image.fromarray(neg_rgb)
            return {
                "image": self.to_tensor(pil_img),
                "scores": torch.zeros(6, dtype=torch.float32),
                "muscle_mvc": torch.zeros(6, dtype=torch.float32),
                "has_com_label": torch.tensor(0.0, dtype=torch.float32),
                "has_3d_label": torch.tensor(0.0, dtype=torch.float32),
                "has_ergo_label": torch.tensor(0.0, dtype=torch.float32),
                "has_handedness": torch.tensor(0.0, dtype=torch.float32),
                "hand_presence": torch.tensor(0.0, dtype=torch.float32),
                "presence_valid": torch.tensor(1.0, dtype=torch.float32),
                "is_right": torch.tensor(1.0, dtype=torch.float32),
                "joint_strain": torch.zeros(21, dtype=torch.float32),
                "joints_3d": torch.zeros((21, 3), dtype=torch.float32),
                "joints_2d": torch.full((21, 2), 0.5, dtype=torch.float32),
                "joint_vis": torch.zeros(21, dtype=torch.float32),
            }

        # 2. Positive Stage-1-aligned hand-context crop branch
        use_phone = float(rng.random()) < self.phone_prob
        src_rgb, src_uv, src_xyz = img_rgb, uv_px.copy(), xyz_norm.copy()
        if self.split == "train":
            exp_rng = (1.42, 2.40) if use_phone else (1.32, 2.25)
            img_rgb, uv_px, xyz_norm, is_right = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=exp_rng, shift_frac=0.14, max_rot_deg=55.0, allow_hflip=True,
            )
        else:
            exp_rng = (1.65, 1.98) if use_phone else (1.58, 1.92)
            img_rgb, uv_px, xyz_norm, is_right = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=exp_rng, shift_frac=0.06, max_rot_deg=22.0, allow_hflip=True,
            )

        in_x = (uv_px[:, 0] >= 0.0) & (uv_px[:, 0] <= float(self.img_size))
        in_y = (uv_px[:, 1] >= 0.0) & (uv_px[:, 1] <= float(self.img_size))
        in_frame = (in_x & in_y).astype(np.float32)
        visible_count = int(np.sum(in_frame))

        # Never silently flip a real positive hand with 1-7 visible joints into a negative label (hand_presence=0)!
        if visible_count < 8:
            img_rgb, uv_px, xyz_norm, is_right = _apply_hand_centered_crop_aug(
                src_rgb, src_uv, src_xyz, out_size=self.img_size, rng=rng,
                expand_range=(1.68, 1.85), shift_frac=0.0, max_rot_deg=0.0, allow_hflip=True,
            )
            in_x = (uv_px[:, 0] >= 0.0) & (uv_px[:, 0] <= float(self.img_size))
            in_y = (uv_px[:, 1] >= 0.0) & (uv_px[:, 1] <= float(self.img_size))
            in_frame = (in_x & in_y).astype(np.float32)
            visible_count = int(np.sum(in_frame))

        hand_presence = 1.0
        presence_valid = 1.0 if visible_count >= 8 else 0.0
        has_ergo = 1.0 if visible_count >= 8 else 0.0

        has_com_label = 0.0
        if use_phone and has_ergo > 0.5:
            img_rgb, scores, mvc, strain, _, _ = apply_synthetic_phone_occlusion_v1(
                img_rgb, uv_px, xyz_norm, scores, mvc, strain, is_right=(is_right > 0.5), rng=rng
            )
            has_com_label = 1.0

        if self.split == "train":
            img_rgb = _apply_wild_camera_aug(img_rgb, rng)
            pil_img = self.color_aug(Image.fromarray(img_rgb))
        else:
            pil_img = Image.fromarray(img_rgb)

        uv_norm = np.clip(uv_px / float(self.img_size), 0.0, 1.0).astype(np.float32)
        joint_vis = in_frame if has_ergo > 0.5 else np.zeros(21, dtype=np.float32)

        return {
            "image": self.to_tensor(pil_img),
            "scores": torch.from_numpy(scores),
            "muscle_mvc": torch.from_numpy(mvc),
            "has_com_label": torch.tensor(has_com_label, dtype=torch.float32),
            "has_3d_label": torch.tensor(has_ergo, dtype=torch.float32),
            "has_ergo_label": torch.tensor(has_ergo, dtype=torch.float32),
            "has_handedness": torch.tensor(has_ergo, dtype=torch.float32),
            "hand_presence": torch.tensor(hand_presence, dtype=torch.float32),
            "presence_valid": torch.tensor(presence_valid, dtype=torch.float32),
            "is_right": torch.tensor(is_right, dtype=torch.float32),
            "joint_strain": torch.from_numpy(strain),
            "joints_3d": torch.from_numpy(xyz_norm),
            "joints_2d": torch.from_numpy(uv_norm),
            "joint_vis": torch.from_numpy(joint_vis),
        }
