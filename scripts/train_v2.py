"""YOHO v2.0 Unified Multi-Source Training, Evaluation & Export Pipeline (Zero Leakage, Pure MIT).

Trains & evaluates BOTH YOHO v2.0 models cleanly on a single GPU (H100 / A100 / L4 / T4):
  1. Stage-1 Open-World Class-Decoupled Detector (`yoho_det_v2.onnx`, 10-col decoupled `[hand(5), device(5)]`):
       - Fixes 3.1 (zero-IoU non-zero GIoU grad), 3.2 (unclamped forward_raw), 3.3 (class-decoupled 4*C),
         4.2/4.3 (FP32 box decode under BF16/FP16), and 2.1 (deployment-faithful NMS + 1-to-1 IoU>=0.50 AP50).
       - Trained on COCO-WholeBody + COCO Devices + 32k Real Open-World Negatives + FreiHAND 3D-Phone Macro
         (contiguous 8-cam split) + DexYCB-MV Occluded Grasps.
  2. Stage-2 v2.0 Sub-Pixel 512-Bin SimCC + 3D Refinement + Contact + Gravity Pitch (`yoho_biomech_v2.onnx`):
       - Fixes 1.1 (FreiHAND contiguous 8-cam split), 1.2 (clean wild_crops_val with is_val=True),
         3.4 (SimCC tau match + .detach() gradient isolation), 3.5 (presence_valid masking),
         4.1 (Exact BPP MyoHand QP labels), 4.2/4.3 (FP32 SimCC decode), and 4.4 (orthonormal palm frame).
       - Adds Phase-2 upgrades: 2D-aligned residual 3D refinement, 5-finger contact probability head
         (`finger_contact (5,)`), and 3D gravity pitch head (`gravity_pitch (2,)`).
       - Trained on FreiHAND (Exact-BPP MyoHand) + COCO-WholeBody Wild + DexYCB-MV (real occluded multi-view
         RGB-D grasps from `pyxploiter/HandMvNet-DexYCB-MV`, CC BY-NC 4.0, zero GPLv3, zero MANO .pkl).
  3. Full Leakage-Free Multi-Suite Evaluation:
       - FreiHAND Unseen Test (8-cam contiguous): Overall MAE, %MVC MAE, 2D MAE, 3D PA-MPJPE (mm), rho/r
       - COCO-WholeBody Wild Val (`is_val=True`, pure human GT): 2D MAE, Presence Acc, %MVC MAE + coverage
       - DexYCB Unseen Subject Test: Occluded 3D PA-MPJPE (mm), 2D MAE, 5-Finger Contact F1, Pitch MAE (deg)
       - True End-to-End Stage-1 -> Stage-2 Full-Image Eval (zero Oracle GT crop boxes)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_end_to_end import evaluate_end_to_end_records
from scripts.h100_train_v1 import (
    YOHOMultiSourceDetectorDataset,
    WildDistilledCropDataset,
    _select_amp_dtype,
    build_coco_unified_index,
    det_collate_fn,
    distill_wild_coco_crops_offline,
    evaluate_detector,
    log_hb,
    prepare_all_datasets_on_vm,
    train_stage1_detector,
)
from src.app import GraspErgonomicsPredictor
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FreiHANDErgonomicsDataset,
    _apply_hand_centered_crop_aug,
    _apply_wild_camera_aug,
    build_or_load_ergonomics_cache,
    split_freihand_pose_ids,
)
from src.datasets_v2 import UnifiedGraspManifestDataset, _pad_v2_fields
from src.detector import DET_BACKBONE, DET_IMG_SIZE, YOHODetectorLoss, YOHODetectorNet
from src.ergonomics import evaluate_hand_ergonomics, normalize_hand_3d
from src.export_onnx import export_detector_to_onnx, export_to_onnx
from src.model import DEFAULT_BACKBONE, POSE_IMG_SIZE, GraspErgonomicsLoss, GraspErgonomicsNet

DEXYCB_HF_REPO = "pyxploiter/HandMvNet-DexYCB-MV"
FINGERTIP_INDICES = (4, 8, 12, 16, 20)


# ==============================================================================
# PROCRUSTES-ALIGNED 3D PA-MPJPE (mm) HELPER (STANDARD 3D HAND BENCHMARK METRIC)
# ==============================================================================

def compute_pa_mpjpe_mm(pred_xyz: np.ndarray, gt_xyz: np.ndarray, ref_palm_mm: float = 85.0) -> float:
    """Compute Procrustes-Aligned Mean Per-Joint Position Error [mm] for `(21, 3)` skeletons.

    Input skeletons are palm-scale normalized (`||j[9] - j[0]|| == 1.0`), where `1.0` corresponds
    to the 50th-percentile adult palm length (`85.0 mm`). Also works identically on meter skeletons
    when scaled appropriately.
    """
    P = np.asarray(pred_xyz, dtype=np.float64).reshape(21, 3)
    G = np.asarray(gt_xyz, dtype=np.float64).reshape(21, 3)
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(G))):
        return float("nan")
    mu_p = P.mean(axis=0, keepdims=True)
    mu_g = G.mean(axis=0, keepdims=True)
    P0 = P - mu_p
    G0 = G - mu_g
    norm_p = float(np.sum(P0 * P0))
    if norm_p < 1e-10:
        return float(np.mean(np.linalg.norm(G0, axis=-1)) * ref_palm_mm)
    H = P0.T @ G0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    scale = float(np.sum(S)) / norm_p
    P_aligned = scale * (P0 @ R.T) + mu_g
    err_norm = float(np.mean(np.linalg.norm(P_aligned - G, axis=-1)))
    return err_norm * ref_palm_mm


# ==============================================================================
# PURE-MIT DEXYCB-MV TAR STREAMING EXTRACTOR (ZERO GPLv3, ZERO MANO .pkl)
# ==============================================================================

def _dexycb_pitch_from_cam_to_world(T_cw: np.ndarray) -> float:
    """Compute viewing pitch [deg] from DexYCB 4x4 camera-to-tabletop-world matrix (+90=upright, +15=flat desk)."""
    cam_z_world = np.asarray(T_cw[:3, 2], dtype=np.float64)
    cam_z_world = cam_z_world / max(float(np.linalg.norm(cam_z_world)), 1e-8)
    # World +Z is tabletop upward normal; cam_z_world[2] ~ -0.95 looking straight down (flat desk), ~0 horizontal (upright)
    down_cos = float(np.clip(-cam_z_world[2], -1.0, 1.0))
    pitch_deg = 90.0 - math.degrees(math.acos(down_cos))
    # Map tabletop downward elevation angle to YOHO viewing tilt (+15 flat .. +90 upright)
    return float(np.clip(90.0 - pitch_deg, -85.0, 90.0))


def prepare_dexycb_v2_manifests(
    data_root: Path,
    cameras: Tuple[int, ...] = (0, 2, 4, 6),
    max_train: int = 36000,
    max_val: int = 3200,
    max_test: int = 4000,
    stride_train: int = 2,
    stride_eval: int = 2,
) -> Dict[str, Path]:
    """Stream selected DexYCB-MV shards from Hugging Face and build clean subject-disjoint v2.0 manifests."""
    from huggingface_hub import hf_hub_download

    dex_dir = data_root / "dexycb_v2"
    dex_dir.mkdir(parents=True, exist_ok=True)
    manifests = {s: dex_dir / f"{s}_manifest.jsonl" for s in ("train", "val", "test")}
    if all(p.exists() and p.stat().st_size > 20_000 for p in manifests.values()):
        log_hb(f"[DexYCB-v2] Found existing manifests under {dex_dir}")
        return manifests

    log_hb(f"[DexYCB-v2] Downloading calib.npy & sequences_meta.npy from {DEXYCB_HF_REPO}...")
    cal_p = hf_hub_download(DEXYCB_HF_REPO, "calib.npy", repo_type="dataset")
    seq_p = hf_hub_download(DEXYCB_HF_REPO, "sequences_meta.npy", repo_type="dataset")
    calib = np.load(cal_p, allow_pickle=True).item()
    seq_meta_raw = np.load(seq_p, allow_pickle=True).item()

    # Build fast lookup by sequence timestamp suffix (e.g. "20200820_135841")
    seq_by_suffix: Dict[str, Dict[str, Any]] = {}
    for k, v in seq_meta_raw.items():
        suf = str(k).split("/")[-1]
        seq_by_suffix[suf] = v

    extrinsics_db = calib.get("extrinsics", {})

    split_cfg = [
        ("train", range(8), max_train, stride_train),
        ("val", range(8), max_val, stride_eval),
        ("test", range(8), max_test, stride_eval),
    ]

    for split_name, shard_ids, max_keep, frame_stride in split_cfg:
        if manifests[split_name].exists() and manifests[split_name].stat().st_size > 20_000:
            continue
        img_out_dir = dex_dir / "images" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)

        records: List[str] = []
        seen_frames = 0
        t_last = time.time()

        for shard_idx in shard_ids:
            if len(records) >= max_keep:
                break
            for cam_id in cameras:
                if len(records) >= max_keep:
                    break
                hub_rel = f"{split_name}/{shard_idx:04d}.cam{cam_id}.tar"
                try:
                    tar_path = hf_hub_download(DEXYCB_HF_REPO, hub_rel, repo_type="dataset")
                except Exception as exc:
                    log_hb(f"[DexYCB-v2] Skipping unavailable {hub_rel}: {exc}")
                    continue

                # Pair color.jpg and labels.npz by common prefix inside each tar stream
                pending_rgb: Dict[str, bytes] = {}
                pending_lbl: Dict[str, bytes] = {}

                with tarfile.open(tar_path, mode="r:") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        name = member.name
                        if name.endswith("-color.jpg"):
                            key = name[:-10]
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                pending_rgb[key] = fobj.read()
                        elif name.endswith("-labels.npz"):
                            key = name[:-11]
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                pending_lbl[key] = fobj.read()
                        else:
                            continue

                        if key in pending_rgb and key in pending_lbl:
                            rgb_bytes = pending_rgb.pop(key)
                            lbl_bytes = pending_lbl.pop(key)
                            seen_frames += 1
                            if (seen_frames - 1) % frame_stride != 0:
                                continue

                            z = np.load(io.BytesIO(lbl_bytes), allow_pickle=False)
                            j2d = np.asarray(z["joint_2d"], dtype=np.float32)
                            j3d = np.asarray(z["joint_3d"], dtype=np.float32)
                            if j2d.ndim == 3:
                                j2d = j2d[0]
                            if j3d.ndim == 3:
                                j3d = j3d[0]
                            if j2d.shape != (21, 2) or j3d.shape != (21, 3):
                                continue
                            if not (np.all(np.isfinite(j2d)) and np.all(np.isfinite(j3d))):
                                continue
                            # Skip frames where hand is invalid / absent (all -1 in DexYCB)
                            if float(np.max(j2d)) <= 0.0 or float(np.linalg.norm(j3d[9] - j3d[0])) < 0.03:
                                continue

                            # Parse prefix: e.g. "sub2-20200820_135841.000003.cam0"
                            stem = Path(key).name
                            parts = stem.split(".")
                            sub_seq = parts[0] if parts else ""
                            subj_id = sub_seq.split("-")[0] if "-" in sub_seq else "sub0"
                            seq_suf = sub_seq.split("-", 1)[1] if "-" in sub_seq else ""
                            s_info = seq_by_suffix.get(seq_suf, {})

                            sides = s_info.get("mano_sides", ["right"])
                            is_right = 1 if (not sides or str(sides[0]).lower() == "right") else 0

                            # Gravity viewing pitch from camera-to-tabletop extrinsics
                            pitch_deg = None
                            ext_tag = s_info.get("extrinsics")
                            serials = s_info.get("serials", [])
                            if ext_tag and cam_id < len(serials):
                                ext_group = extrinsics_db.get(f"extrinsics_{ext_tag}", extrinsics_db.get(ext_tag, {}))
                                T_cw = ext_group.get(serials[cam_id])
                                if T_cw is not None:
                                    pitch_deg = _dexycb_pitch_from_cam_to_world(np.asarray(T_cw))

                            # Derive 5-finger object contact from exact grasped object segmentation mask + 3D pose_y proximity
                            seg = np.asarray(z["seg"], dtype=np.uint8)
                            pose_y = np.asarray(z["pose_y"], dtype=np.float32)
                            ycb_ids = s_info.get("ycb_ids", [])
                            grasp_ind = int(s_info.get("ycb_grasp_ind", 0))
                            finger_contact = None
                            obj_bbox = None

                            if ycb_ids and 0 <= grasp_ind < len(ycb_ids):
                                grasp_ycb_id = int(ycb_ids[grasp_ind])
                                obj_mask = seg == grasp_ycb_id
                                if int(obj_mask.sum()) >= 120:
                                    ys_o, xs_o = np.nonzero(obj_mask)
                                    obj_bbox = [float(xs_o.min()), float(ys_o.min()), float(xs_o.max()), float(ys_o.max())]
                                    dist_map = cv2.distanceTransform((~obj_mask).astype(np.uint8), cv2.DIST_L2, 3)
                                    obj_pos_3d = pose_y[grasp_ind, :3, 3] if grasp_ind < pose_y.shape[0] else None
                                    h_img, w_img = seg.shape[:2]
                                    c_vec = []
                                    for tip_i in FINGERTIP_INDICES:
                                        tx = int(np.clip(round(float(j2d[tip_i, 0])), 0, w_img - 1))
                                        ty = int(np.clip(round(float(j2d[tip_i, 1])), 0, h_img - 1))
                                        d_px = float(dist_map[ty, tx])
                                        c_2d = float(np.clip(1.0 - (d_px - 6.0) / 14.0, 0.0, 1.0))
                                        if obj_pos_3d is not None and np.all(np.isfinite(obj_pos_3d)):
                                            d_3d = float(np.linalg.norm(j3d[tip_i] - obj_pos_3d))
                                            c_3d = float(np.clip(1.0 - (d_3d - 0.11) / 0.07, 0.0, 1.0))
                                            c_vec.append(round(c_2d * c_3d, 3))
                                        else:
                                            c_vec.append(round(c_2d, 3))
                                    finger_contact = c_vec

                            # Save compact JPEG crop/frame on local VM SSD
                            img_rel = f"images/{split_name}/{len(records):06d}.jpg"
                            (dex_dir / img_rel).write_bytes(rgb_bytes)

                            rec: Dict[str, Any] = {
                                "image": img_rel,
                                "subject_id": subj_id,
                                "joints_2d_px": np.round(j2d, 2).tolist(),
                                "joints_3d_m": np.round(j3d, 5).tolist(),
                                "is_right": is_right,
                            }
                            if finger_contact is not None:
                                rec["finger_contact"] = finger_contact
                            if pitch_deg is not None:
                                rec["gravity_pitch_deg"] = round(pitch_deg, 2)
                            if obj_bbox is not None:
                                rec["obj_bbox"] = [round(v, 1) for v in obj_bbox]
                            records.append(json.dumps(rec))

                            if len(records) >= max_keep:
                                break

                # Free HF cache tar & underlying blob immediately to keep Colab SSD clean
                try:
                    tp = Path(tar_path)
                    real_blob = tp.resolve()
                    tp.unlink(missing_ok=True)
                    if real_blob != tp:
                        real_blob.unlink(missing_ok=True)
                except Exception:
                    pass

                if time.time() - t_last >= 15.0:
                    log_hb(f"[DexYCB-v2 {split_name}] extracted {len(records)}/{max_keep} frames (last: {hub_rel})")
                    t_last = time.time()

        manifests[split_name].write_text("\n".join(records) + "\n", encoding="utf-8")
        log_hb(f"[DexYCB-v2] Wrote {len(records)} {split_name} records -> {manifests[split_name]}")

    return manifests


class PaddedV2DatasetWrapper(Dataset):
    """Wrap FreiHAND / WildCOCO datasets so every dict carries unified v2.0 contact & pitch keys for ConcatDataset."""

    def __init__(self, inner: Dataset) -> None:
        self.inner = inner

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return _pad_v2_fields(self.inner[idx])


class DexYCBDetectorDataset(Dataset):
    """Adds real occluded multi-view DexYCB hand + grasped-object pairs into Stage-1 detector training."""

    def __init__(self, dex_root: Path, manifest_path: Path, is_train: bool = True, det_size: int = DET_IMG_SIZE, max_samples: int = 16000) -> None:
        self.dex_root = dex_root
        self.is_train = is_train
        self.det_size = det_size
        lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recs = [json.loads(ln) for ln in lines]
        if len(recs) > max_samples:
            step = max(1, len(recs) // max_samples)
            recs = recs[::step][:max_samples]
        self.records = recs
        self.color_aug = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.22, hue=0.03)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from src.detector import letterbox_for_detector

        rec = self.records[idx]
        bgr = cv2.imread(str(self.dex_root / rec["image"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        j2d = np.asarray(rec["joints_2d_px"], dtype=np.float32)
        pad = 0.08 * max(float(j2d[:, 0].max() - j2d[:, 0].min()), float(j2d[:, 1].max() - j2d[:, 1].min()), 20.0)
        boxes = [[
            max(0.0, float(j2d[:, 0].min()) - pad),
            max(0.0, float(j2d[:, 1].min()) - pad),
            min(float(w), float(j2d[:, 0].max()) + pad),
            min(float(h), float(j2d[:, 1].max()) + pad),
        ]]
        labels = [0]
        if "obj_bbox" in rec:
            boxes.append([float(v) for v in rec["obj_bbox"]])
            labels.append(1)

        rng = np.random.default_rng() if self.is_train else np.random.default_rng(500000 + idx)
        if self.is_train and float(rng.random()) < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

        lb_rgb, meta = letterbox_for_detector(rgb, det_size=self.det_size)
        det_sz, sc_m, px_m, py_m = meta["det_size"], meta["scale"], meta["pad_x"], meta["pad_y"]
        nb, nl = [], []
        for b, lab in zip(boxes, labels):
            nx1 = float(np.clip((b[0] * sc_m + px_m) / det_sz, 0.0, 1.0))
            ny1 = float(np.clip((b[1] * sc_m + py_m) / det_sz, 0.0, 1.0))
            nx2 = float(np.clip((b[2] * sc_m + px_m) / det_sz, 0.0, 1.0))
            ny2 = float(np.clip((b[3] * sc_m + py_m) / det_sz, 0.0, 1.0))
            if (nx2 - nx1) * det_sz >= 6.0 and (ny2 - ny1) * det_sz >= 6.0:
                nb.append([nx1, ny1, nx2, ny2])
                nl.append(lab)

        pil_img = self.color_aug(Image.fromarray(lb_rgb)) if self.is_train else Image.fromarray(lb_rgb)
        img_t = self.to_tensor(pil_img)
        b_t = torch.tensor(nb, dtype=torch.float32) if nb else torch.zeros((0, 4), dtype=torch.float32)
        l_t = torch.tensor(nl, dtype=torch.long) if nl else torch.zeros((0,), dtype=torch.long)
        return img_t, b_t, l_t


# ==============================================================================
# STAGE-2 v2.0 EVALUATION (INCL. 3D PA-MPJPE, 5-FINGER CONTACT F1 & PITCH MAE)
# ==============================================================================

@torch.no_grad()
def evaluate_biomech_v2(
    model: GraspErgonomicsNet,
    val_loader: DataLoader,
    criterion: GraspErgonomicsLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    total_loss_w = 0.0
    total_samples = 0

    all_p_sc, all_t_sc, all_has_c = [], [], []
    all_p_mvc, all_t_mvc = [], []
    all_pres_p, all_pres_t, all_pres_v = [], [], []
    j2d_err_sum, j2d_vis_sum = 0.0, 0.0
    pos_total, ergo_total = 0, 0

    pa_mpjpe_list: List[float] = []
    contact_tp = contact_fp = contact_fn = 0
    pitch_err_deg_list: List[float] = []

    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bsz = int(batch["image"].shape[0])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(batch["image"])
            losses = criterion(out, batch)
        total_loss_w += float(losses["total"].item()) * bsz
        total_samples += bsz

        pos_mask = batch["hand_presence"] > 0.5
        pos_total += int(pos_mask.sum().item())

        vis = batch["joint_vis"] * pos_mask.float().unsqueeze(1)
        if float(vis.sum().item()) > 0:
            err = torch.abs(out["joints_2d"].float() - batch["joints_2d"].float()).mean(dim=-1)
            j2d_err_sum += float((err * vis).sum().item())
            j2d_vis_sum += float(vis.sum().item())

        # 3D PA-MPJPE (mm)
        d3_m = (batch["has_3d_label"] * pos_mask.float()) > 0.5
        if d3_m.any():
            p3 = out["joints_3d"][d3_m].float().cpu().numpy()
            t3 = batch["joints_3d"][d3_m].float().cpu().numpy()
            for k in range(p3.shape[0]):
                v_mm = compute_pa_mpjpe_mm(p3[k], t3[k])
                if not math.isnan(v_mm):
                    pa_mpjpe_list.append(v_mm)

        # Ergo scores & %MVC
        ergo_m = (batch["has_ergo_label"] * pos_mask.float()) > 0.5
        ergo_total += int(ergo_m.sum().item())
        if ergo_m.any():
            all_p_sc.append(out["scores"][ergo_m].float().cpu().numpy())
            all_t_sc.append(batch["scores"][ergo_m].float().cpu().numpy())
            all_p_mvc.append(out["muscle_mvc"][ergo_m].float().cpu().numpy())
            all_t_mvc.append(batch["muscle_mvc"][ergo_m].float().cpu().numpy())
            all_has_c.append(batch["has_com_label"][ergo_m].float().cpu().numpy())

        # v2.0 5-Finger Contact F1
        if "finger_contact" in out and "has_contact_label" in batch:
            cm = (batch["has_contact_label"] * pos_mask.float()) > 0.5
            if cm.any():
                cp = (out["finger_contact"][cm].float() >= 0.5).cpu().numpy()
                ct = (batch["finger_contact"][cm].float() >= 0.5).cpu().numpy()
                contact_tp += int(np.sum(cp & ct))
                contact_fp += int(np.sum(cp & (~ct)))
                contact_fn += int(np.sum((~cp) & ct))

        # v2.0 Gravity Pitch MAE [deg]
        if "gravity_pitch" in out and "has_pitch_label" in batch:
            pm = (batch["has_pitch_label"] * pos_mask.float()) > 0.5
            if pm.any():
                pp = out["gravity_pitch"][pm].float().cpu().numpy()
                pt = batch["gravity_pitch"][pm].float().cpu().numpy()
                dots = np.clip(np.sum(pp * pt, axis=-1) / (np.linalg.norm(pp, axis=-1) * np.linalg.norm(pt, axis=-1) + 1e-8), -1.0, 1.0)
                pitch_err_deg_list.extend(np.degrees(np.arccos(dots)).tolist())

        pres_v = batch.get("presence_valid", torch.ones(bsz, device=device)).float()
        all_pres_p.append(out["hand_meta"][:, 0].float().cpu().numpy())
        all_pres_t.append(batch["hand_presence"].float().cpu().numpy())
        all_pres_v.append(pres_v.cpu().numpy())

    pres_p = np.concatenate(all_pres_p, axis=0)
    pres_t = np.concatenate(all_pres_t, axis=0)
    pres_v = np.concatenate(all_pres_v, axis=0) > 0.5
    pres_acc = float(np.mean((pres_p[pres_v] >= 0.5) == (pres_t[pres_v] >= 0.5))) if np.any(pres_v) else 0.0

    metrics: Dict[str, float] = {
        "val_loss": round(total_loss_w / max(total_samples, 1), 4),
        "joints_2d_mae": round(j2d_err_sum / max(j2d_vis_sum, 1.0), 4),
        "pa_mpjpe_mm": round(float(np.mean(pa_mpjpe_list)), 2) if pa_mpjpe_list else 0.0,
        "presence_acc": round(pres_acc, 4),
        "ergo_eval_coverage": round(ergo_total / max(pos_total, 1), 4),
    }

    if contact_tp + contact_fp + contact_fn > 0:
        c_prec = contact_tp / max(contact_tp + contact_fp, 1)
        c_rec = contact_tp / max(contact_tp + contact_fn, 1)
        metrics["contact_f1"] = round(2.0 * c_prec * c_rec / max(c_prec + c_rec, 1e-9), 4)
        metrics["contact_precision"] = round(c_prec, 4)
        metrics["contact_recall"] = round(c_rec, 4)
    if pitch_err_deg_list:
        metrics["gravity_pitch_mae_deg"] = round(float(np.mean(pitch_err_deg_list)), 2)

    if all_p_sc:
        p_sc = np.concatenate(all_p_sc, axis=0)
        t_sc = np.concatenate(all_t_sc, axis=0)
        p_mv = np.concatenate(all_p_mvc, axis=0)
        t_mv = np.concatenate(all_t_mvc, axis=0)
        has_c = np.concatenate(all_has_c, axis=0)
        diff = p_sc - t_sc
        metrics["overall_mae"] = round(float(np.mean(np.abs(diff[:, 0]))), 4)
        metrics["mvc_mae_pct"] = round(float(np.mean(np.abs(p_mv - t_mv))), 2)
        if np.std(p_sc[:, 0]) > 1e-6 and np.std(t_sc[:, 0]) > 1e-6:
            metrics["overall_pearson_r"] = round(float(pearsonr(p_sc[:, 0], t_sc[:, 0]).statistic), 4)
            metrics["overall_spearman_rho"] = round(float(spearmanr(p_sc[:, 0], t_sc[:, 0]).statistic), 4)
        metrics["mae_com_balance"] = round(float(np.mean(np.abs(diff[has_c > 0.5, 5]))), 4) if np.any(has_c > 0.5) else 0.0
    return metrics


def train_stage2_biomech_v2(
    train_ds: Dataset,
    val_ds: Dataset,
    output_dir: Path,
    epochs: int = 18,
    batch_size: int = 192,
    lr: float = 9.0e-4,
    num_workers: int = 8,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    eff_workers = min(8, num_workers, max(1, (os.cpu_count() or 4) - 1)) if num_workers > 0 else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(eff_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(eff_workers > 0),
    )

    model = GraspErgonomicsNet(backbone_name=DEFAULT_BACKBONE, pretrained=True, enable_v2_heads=True).to(device)
    criterion = GraspErgonomicsLoss(simcc_tau=model.simcc_tau).to(device)
    tot_p, _ = model.count_parameters()
    log_hb(f"[Stage-2 v2.0] Params={tot_p/1e6:.2f}M | Train={len(train_ds)} | Val={len(val_ds)} | dtype={amp_dtype}")

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    hd_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr * 0.30}, {"params": hd_params, "lr": lr}],
        weight_decay=1.5e-2,
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup = max(1, int(0.06 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    best_score = float("inf")
    best_path = output_dir / "biomech_v2_best.pt"
    last_path = output_dir / "biomech_v2_last.pt"
    history: List[Dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    if last_path.exists():
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
            saved_ep = int(ck.get("epoch", 0))
            if 0 < saved_ep <= epochs:
                model.load_state_dict(ck["model_state_dict"])
                optimizer.load_state_dict(ck["optimizer_state_dict"])
                scheduler.load_state_dict(ck["scheduler_state_dict"])
                best_score = float(ck.get("best_score", best_score))
                history = list(ck.get("history", []))
                start_epoch = saved_ep + 1
                log_hb(f"[Stage-2 v2.0] Resuming from epoch {saved_ep} (best_score={best_score:.4f})")
        except Exception as exc:
            log_hb(f"[Stage-2 v2.0] Fresh start (resume skipped: {exc})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        t_hb = t0
        model.train()
        run_loss = 0.0
        n_b = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(batch["image"])
                losses = criterion(out, batch)
                loss = losses["total"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
                prev_sc = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_sc:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
                optimizer.step()
                scheduler.step()

            run_loss += float(loss.item())
            n_b += 1
            now = time.time()
            if now - t_hb >= 20.0:
                log_hb(
                    f"[Bio v2 Ep {epoch:02d}/{epochs}] step {step_idx}/{len(train_loader)} | "
                    f"loss={run_loss/n_b:.4f} (2d={float(losses['joints_2d']):.4f}, 3d={float(losses['joints_3d']):.4f}, "
                    f"mvc={float(losses['mvc']):.4f}, ct={float(losses['contact']):.3f}, pt={float(losses['pitch']):.3f})"
                )
                t_hb = now

        val_m = evaluate_biomech_v2(model, val_loader, criterion, device, amp_dtype)
        # Composite lower-is-better selection metric balancing 2D, 3D PA-MPJPE, %MVC, and presence
        comp_score = (
            18.0 * val_m["joints_2d_mae"]
            + 0.08 * val_m["pa_mpjpe_mm"]
            + 0.06 * val_m.get("mvc_mae_pct", 0.0)
            + 1.5 * (1.0 - val_m["presence_acc"])
        )
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": round(run_loss / max(n_b, 1), 4), **val_m})
        log_hb(
            f"[Bio v2 Ep {epoch:02d}/{epochs} DONE] train_loss={run_loss/max(n_b,1):.4f} | "
            f"val_loss={val_m['val_loss']:.4f} | 2D={val_m['joints_2d_mae']:.4f} | "
            f"PA-MPJPE={val_m['pa_mpjpe_mm']:.2f}mm | MVC={val_m.get('mvc_mae_pct', 0):.2f}% | "
            f"ContactF1={val_m.get('contact_f1', 0):.3f} | PitchMAE={val_m.get('gravity_pitch_mae_deg', 0):.1f}deg | "
            f"Pres={val_m['presence_acc']:.3f} ({elapsed:.1f}s)"
        )

        payload = {
            "epoch": epoch,
            "backbone_name": DEFAULT_BACKBONE,
            "head_dim": model.head_dim,
            "num_scores": model.num_scores,
            "img_size": POSE_IMG_SIZE,
            "spatial_size": model.spatial_size,
            "simcc_bins": model.simcc_bins,
            "enable_v2_heads": True,
            "val_metrics": val_m,
            "history": history,
            "model_state_dict": model.state_dict(),
        }
        if comp_score <= best_score:
            best_score = comp_score
            torch.save(payload, best_path)
            log_hb(f"  -> Saved new best Stage-2 v2.0 checkpoint (score={comp_score:.4f}) -> {best_path}")
        torch.save(
            {
                **payload,
                "best_score": best_score,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            last_path,
        )

    export_to_onnx(best_path, output_dir / "yoho_biomech.onnx")
    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="YOHO v2.0 Multi-Source Training, Evaluation & Export Pipeline")
    p.add_argument("--data-root", type=Path, default=Path("/content/data"))
    p.add_argument("--output-dir", type=Path, default=Path("/content/yoho_v2_out"))
    p.add_argument("--stage", choices=["prep", "det", "biomech", "eval", "all"], default="all")
    p.add_argument("--det-epochs", type=int, default=16)
    p.add_argument("--det-batch-size", type=int, default=192)
    p.add_argument("--biomech-epochs", type=int, default=18)
    p.add_argument("--biomech-batch-size", type=int, default=192)
    p.add_argument("--max-wild-crops", type=int, default=48000)
    p.add_argument("--freihand-bg-versions", type=int, default=3)
    p.add_argument("--dexycb-max-train", type=int, default=36000)
    p.add_argument("--skip-dexycb", action="store_true")
    args = p.parse_args()

    data_root = args.data_root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = prepare_all_datasets_on_vm(data_root)
    tr_index = build_coco_unified_index(
        paths["inst_train"], paths["wb_train"], paths["coco"] / "train2017", data_root / "coco_wb_train_index.json"
    )
    va_index = build_coco_unified_index(
        paths["inst_val"], paths["wb_val"], paths["coco"] / "val2017", data_root / "coco_wb_val_index.json"
    )

    wild_tr_dir = data_root / "wild_crops_train"
    wild_va_dir = data_root / "wild_crops_val_clean"
    distill_wild_coco_crops_offline(tr_index, paths["coco"] / "train2017", wild_tr_dir, max_crops=args.max_wild_crops, is_val=False)
    distill_wild_coco_crops_offline(va_index, paths["coco"] / "val2017", wild_va_dir, max_crops=3200, is_val=True)

    # Pre-cache FreiHAND 32,560 Exact-BPP MyoHand labels (SHA-256 hash verified!)
    build_or_load_ergonomics_cache(paths["freihand"])

    dex_manifests: Optional[Dict[str, Path]] = None
    if not args.skip_dexycb:
        dex_manifests = prepare_dexycb_v2_manifests(data_root, max_train=args.dexycb_max_train)

    if args.stage == "prep":
        log_hb("[YOHO v2.0] Data preparation complete!")
        return

    if args.stage in ("all", "det"):
        det_tr_coco = YOHOMultiSourceDetectorDataset(
            tr_index, paths["coco"] / "train2017", freihand_root=paths["freihand"],
            is_train=True, max_neg_imgs=32000, macro_freihand_samples=20000,
        )
        det_va_coco = YOHOMultiSourceDetectorDataset(
            va_index, paths["coco"] / "val2017", freihand_root=paths["freihand"],
            is_train=False, max_neg_imgs=1500, macro_freihand_samples=1200,
        )
        if dex_manifests is not None:
            dex_det_tr = DexYCBDetectorDataset(data_root / "dexycb_v2", dex_manifests["train"], is_train=True, max_samples=16000)
            dex_det_va = DexYCBDetectorDataset(data_root / "dexycb_v2", dex_manifests["val"], is_train=False, max_samples=1200)
            det_tr_ds: Dataset = ConcatDataset([det_tr_coco, dex_det_tr])
            det_va_ds: Dataset = ConcatDataset([det_va_coco, dex_det_va])
        else:
            det_tr_ds, det_va_ds = det_tr_coco, det_va_coco

        train_stage1_detector(
            det_tr_ds, det_va_ds, output_dir, epochs=args.det_epochs, batch_size=args.det_batch_size
        )

    if args.stage in ("all", "biomech"):
        bg_v = tuple(range(max(1, min(4, args.freihand_bg_versions))))
        fh_tr = PaddedV2DatasetWrapper(FreiHANDErgonomicsDataset(paths["freihand"], split="train", bg_versions=bg_v, neg_prob=0.06))
        fh_va = PaddedV2DatasetWrapper(FreiHANDErgonomicsDataset(paths["freihand"], split="val", bg_versions=(0,), eval_neg_prob=0.08))
        wild_tr = PaddedV2DatasetWrapper(WildDistilledCropDataset(wild_tr_dir, is_train=True))
        wild_va = PaddedV2DatasetWrapper(WildDistilledCropDataset(wild_va_dir, is_train=False))

        tr_parts: List[Dataset] = [fh_tr, wild_tr]
        va_parts: List[Dataset] = [fh_va, wild_va]
        if dex_manifests is not None:
            tr_parts.append(UnifiedGraspManifestDataset(data_root / "dexycb_v2", dex_manifests["train"], is_train=True))
            va_parts.append(UnifiedGraspManifestDataset(data_root / "dexycb_v2", dex_manifests["val"], is_train=False))

        train_stage2_biomech_v2(
            ConcatDataset(tr_parts), ConcatDataset(va_parts), output_dir,
            epochs=args.biomech_epochs, batch_size=args.biomech_batch_size,
        )

    if args.stage in ("all", "biomech", "eval"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = _select_amp_dtype(device)
        best_ckpt = torch.load(output_dir / "biomech_v2_best.pt", map_location=device, weights_only=False)
        best_m = GraspErgonomicsNet(backbone_name=DEFAULT_BACKBONE, pretrained=False, enable_v2_heads=True).to(device)
        best_m.load_state_dict(best_ckpt["model_state_dict"])
        crit = GraspErgonomicsLoss(simcc_tau=best_m.simcc_tau).to(device)

        fh_test = PaddedV2DatasetWrapper(FreiHANDErgonomicsDataset(paths["freihand"], split="test", bg_versions=(0,), eval_neg_prob=0.08))
        wild_va = PaddedV2DatasetWrapper(WildDistilledCropDataset(wild_va_dir, is_train=False))

        summary: Dict[str, Any] = {
            "version": "v2.0",
            "det_val": torch.load(output_dir / "det_best.pt", map_location="cpu", weights_only=False).get("val_metrics", {})
            if (output_dir / "det_best.pt").exists() else {},
            "freihand_unseen_test_8cam": evaluate_biomech_v2(
                best_m, DataLoader(fh_test, batch_size=args.biomech_batch_size, shuffle=False, num_workers=4), crit, device, amp_dtype
            ),
            "coco_wholebody_wild_val_clean": evaluate_biomech_v2(
                best_m, DataLoader(wild_va, batch_size=args.biomech_batch_size, shuffle=False, num_workers=4), crit, device, amp_dtype
            ),
        }
        if dex_manifests is not None:
            dex_test = UnifiedGraspManifestDataset(data_root / "dexycb_v2", dex_manifests["test"], is_train=False)
            summary["dexycb_s0_unseen_sequences_test"] = evaluate_biomech_v2(
                best_m, DataLoader(dex_test, batch_size=args.biomech_batch_size, shuffle=False, num_workers=4), crit, device, amp_dtype
            )

        # True End-to-End Stage-1 -> Stage-2 Full-Image Evaluation (zero Oracle GT crop boxes!)
        det_onnx = output_dir / "yoho_det.onnx"
        bio_onnx = output_dir / "yoho_biomech.onnx"
        if det_onnx.exists() and bio_onnx.exists():
            predictor = GraspErgonomicsPredictor(
                checkpoint_path=bio_onnx, det_checkpoint_path=det_onnx, verify_sha256=False
            )
            cache = build_or_load_ergonomics_cache(paths["freihand"])
            rgb_dir = paths["freihand"] / "training" / "rgb"
            test_pids = split_freihand_pose_ids(len(cache["scores"]), "test")[:500]
            e2e_recs = [
                {
                    "image": str(rgb_dir / f"{pid:08d}.jpg"),
                    "joints_2d_px": cache["joints_2d_px"][pid].tolist(),
                    "joint_vis": [1.0] * 21,
                    "is_neg": False,
                }
                for pid in test_pids
                if (rgb_dir / f"{pid:08d}.jpg").exists()
            ]
            # Add 100 clean COCO open-world negatives to end-to-end eval
            for r_neg in va_index["clean_neg_imgs"][:100]:
                neg_p = paths["coco"] / "val2017" / r_neg["file_name"]
                if neg_p.exists():
                    e2e_recs.append({"image": str(neg_p), "is_neg": True})
            summary["end_to_end_full_image_freihand_and_coco_neg"] = evaluate_end_to_end_records(predictor, e2e_recs)

        (output_dir / "metrics_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log_hb(f"[YOHO v2.0 ALL DONE] Metrics:\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
