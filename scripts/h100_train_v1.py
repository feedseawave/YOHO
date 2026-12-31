"""Self-contained Colab H100/A100 Data Prep, Offline 3D Distillation & 2-Stage Pure-ONNX Training (YOHO v1.0).

Trains BOTH MediaPipe-free pure-ONNX models from scratch/ImageNet-backbones:
  1. `yoho_det.onnx` (~4.5M MobileNetV3-Large BiFPN Anchor-Free `hand` + `device` detector, 384x384):
     - Trained on COCO 2017 + COCO-WholeBody v1.0 (`hand` boxes + `cell phone/remote/mouse` boxes +
       35,000+ real open-world hand-free negatives: croissants/food, cups, books, laptops, pets, rooms)
       + Macro Close-Up Hand/Phone Zoom Augmentation + FreiHAND 3D-Phone Macro Close-Ups!
  2. `yoho_biomech.onnx` (~10.7M ConvNeXt-Pico 4-Stage 64x64 FPN + 512-bin SimCC + MyoHand %MVC, 256x256):
     - Trained on:
         (a) Real In-The-Wild COCO-WholeBody Hand Crops (~85k real crops) with human 2D keypoints +
             sanity-gated offline 3D lifting + real COCO phone-box Newtonian CoM & 39-Muscle MyoHand labels;
         (b) FreiHAND Multi-View 3D GT (104k crops) + 3D-Perspective Smartphone Through-Occlusion & MyoHand %MVC;
         (c) Real COCO Open-World Hard-Negative Crops (~25k crops: food/croissants, standalone phones, faces, sleeves).

Includes 20-second foreground heartbeats (`flush=True`) to keep Colab's Jupyter kernel BUSY and prevent idle timeouts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biomechanics import DeviceMechanicsSpec
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INFERENCE_CROP_EXPAND,
    FreiHANDErgonomicsDataset,
    _apply_wild_camera_aug,
    build_or_load_ergonomics_cache,
    extract_hand_context_crop,
)
from src.detector import (
    DET_BACKBONE,
    DET_IMG_SIZE,
    YOHODetectorLoss,
    YOHODetectorNet,
    box_iou_pairwise,
    letterbox_for_detector,
)
from src.ergonomics import (
    SUBSCORE_NAMES,
    check_hand_skeleton_sanity,
    evaluate_hand_ergonomics,
    normalize_hand_3d,
)
from src.export_onnx import export_detector_to_onnx, export_to_onnx
from src.model import DEFAULT_BACKBONE, POSE_IMG_SIZE, GraspErgonomicsLoss, GraspErgonomicsNet
from src.phone_aug import apply_synthetic_phone_occlusion_v1

COCO_DEVICE_CAT_IDS = {77, 75, 74}  # 77: cell phone, 75: remote, 74: mouse
COCO_HARD_NEG_CAT_IDS = {
    44, 46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,  # cups, bowls, food, pizza, donut, cake
    62, 63, 64, 65, 67, 72, 73, 76, 84, 85, 86,                  # furniture, plant, tv, laptop, keyboard, book, vase
    16, 17, 18,                                                  # bird, cat, dog
}


def log_hb(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_cmd_with_heartbeat(cmd: List[str], desc: str, interval: float = 18.0) -> None:
    log_hb(f"Starting: {desc} -> {' '.join(cmd[:5])}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last_hb = time.time()
    tail_lines: List[str] = []
    assert proc.stdout is not None
    while True:
        ret = proc.poll()
        line = proc.stdout.readline()
        if line:
            s = line.strip()
            if s:
                tail_lines.append(s)
                if len(tail_lines) > 15:
                    tail_lines.pop(0)
        now = time.time()
        if now - last_hb >= interval:
            latest = tail_lines[-1][:100] if tail_lines else "working..."
            log_hb(f"[Heartbeat] {desc}: {latest}")
            last_hb = now
        if ret is not None and not line:
            break
        if not line:
            time.sleep(0.25)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (code={proc.returncode}):\n" + "\n".join(tail_lines))
    log_hb(f"Finished: {desc}")


def download_file_fast(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        log_hb(f"Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    aria = shutil.which("aria2c")
    if aria:
        run_cmd_with_heartbeat(
            [aria, "-x", "16", "-s", "16", "-k", "4M", "--allow-overwrite=true",
             "--console-log-level=warn", "--summary-interval=10",
             "-d", str(dest.parent), "-o", dest.name, url],
            desc=desc,
        )
    else:
        run_cmd_with_heartbeat(["curl", "-L", "--retry", "3", "-o", str(dest), url], desc=desc)
    return dest


def unzip_fast(zip_path: Path, target_dir: Path, marker: Path, desc: str) -> None:
    if marker.exists():
        log_hb(f"Already unzipped: {marker}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    unzip_bin = shutil.which("unzip")
    if unzip_bin:
        run_cmd_with_heartbeat([unzip_bin, "-q", "-o", str(zip_path), "-d", str(target_dir)], desc=desc)
    else:
        log_hb(f"Extracting {zip_path} with Python zipfile...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            t_last = time.time()
            for i, m in enumerate(members):
                zf.extract(m, target_dir)
                if time.time() - t_last >= 18.0:
                    log_hb(f"[Heartbeat] {desc}: {i}/{len(members)} files")
                    t_last = time.time()


def ensure_coco_wholebody_jsons(ann_dir: Path) -> Tuple[Path, Path]:
    """Download official COCO-WholeBody v1.0 train/val JSONs via gdown, with HF Hub fallback."""
    ann_dir.mkdir(parents=True, exist_ok=True)
    tr_json = ann_dir / "coco_wholebody_train_v1.0.json"
    va_json = ann_dir / "coco_wholebody_val_v1.0.json"

    for out_p, gdrive_id, label in [
        (va_json, "1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb", "COCO-WholeBody Val JSON"),
        (tr_json, "1thErEToRbmM9uLNi1JXXfOsaS5VK2FXf", "COCO-WholeBody Train JSON"),
    ]:
        if out_p.exists() and out_p.stat().st_size > 5_000_000:
            log_hb(f"Found {out_p.name} ({out_p.stat().st_size / 1e6:.1f} MB)")
            continue
        try:
            import gdown  # type: ignore
            log_hb(f"Downloading {label} via gdown ({gdrive_id})...")
            gdown.download(id=gdrive_id, output=str(out_p), quiet=False)
        except Exception as exc:
            log_hb(f"gdown failed for {label} ({exc}); will try CLI gdown...")
            gdown_bin = shutil.which("gdown")
            if gdown_bin:
                run_cmd_with_heartbeat([gdown_bin, gdrive_id, "-O", str(out_p)], desc=label)

    if not tr_json.exists() or tr_json.stat().st_size < 5_000_000:
        raise RuntimeError("Failed to download coco_wholebody_train_v1.0.json")
    return tr_json, va_json


def prepare_all_datasets_on_vm(data_root: Path) -> Dict[str, Path]:
    """Download & unpack FreiHAND + COCO 2017 + COCO-WholeBody on H100/A100 local NVMe."""
    freihand_dir = data_root / "freihand"
    coco_dir = data_root / "coco"
    freihand_dir.mkdir(parents=True, exist_ok=True)
    coco_dir.mkdir(parents=True, exist_ok=True)

    # 1. FreiHAND (4.4 GB)
    if not (freihand_dir / "training_xyz.json").exists():
        fh_zip = download_file_fast(
            "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip",
            data_root / "FreiHAND_pub_v2.zip",
            "Download FreiHAND_pub_v2.zip",
        )
        unzip_fast(fh_zip, freihand_dir, freihand_dir / "training_xyz.json", "Unzip FreiHAND")
        fh_zip.unlink(missing_ok=True)

    # 2. COCO 2017 Annotations + Val2017 + Train2017
    ann_dir = coco_dir / "annotations"
    if not (ann_dir / "instances_train2017.json").exists():
        ann_zip = download_file_fast(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            data_root / "annotations_trainval2017.zip",
            "Download COCO 2017 Annotations",
        )
        unzip_fast(ann_zip, coco_dir, ann_dir / "instances_train2017.json", "Unzip COCO Annotations")
        ann_zip.unlink(missing_ok=True)

    if not (coco_dir / "val2017" / "000000000139.jpg").exists():
        val_zip = download_file_fast(
            "http://images.cocodataset.org/zips/val2017.zip",
            data_root / "val2017.zip",
            "Download COCO val2017.zip (1 GB)",
        )
        unzip_fast(val_zip, coco_dir, coco_dir / "val2017" / "000000000139.jpg", "Unzip COCO val2017")
        val_zip.unlink(missing_ok=True)

    if not (coco_dir / "train2017" / "000000000009.jpg").exists():
        tr_zip = download_file_fast(
            "http://images.cocodataset.org/zips/train2017.zip",
            data_root / "train2017.zip",
            "Download COCO train2017.zip (18 GB)",
        )
        unzip_fast(tr_zip, coco_dir, coco_dir / "train2017" / "000000000009.jpg", "Unzip COCO train2017")
        tr_zip.unlink(missing_ok=True)

    wb_train, wb_val = ensure_coco_wholebody_jsons(ann_dir)
    return {
        "freihand": freihand_dir,
        "coco": coco_dir,
        "inst_train": ann_dir / "instances_train2017.json",
        "inst_val": ann_dir / "instances_val2017.json",
        "wb_train": wb_train,
        "wb_val": wb_val,
    }


def build_coco_unified_index(
    inst_json: Path,
    wb_json: Path,
    img_dir: Path,
    cache_json: Path,
) -> Dict[str, Any]:
    """Merge COCO `instances` (`cell phone/remote/mouse` + negative tags) and `COCO-WholeBody` (`hand` boxes & 21 kpts)."""
    if cache_json.exists() and cache_json.stat().st_size > 100_000:
        log_hb(f"Loading cached unified index {cache_json}...")
        return json.loads(cache_json.read_text(encoding="utf-8"))

    log_hb(f"Parsing {inst_json.name} and {wb_json.name}...")
    inst = json.loads(inst_json.read_text(encoding="utf-8"))
    wb = json.loads(wb_json.read_text(encoding="utf-8"))

    images: Dict[int, Dict[str, Any]] = {}
    for im in inst["images"]:
        iid = int(im["id"])
        images[iid] = {
            "id": iid,
            "file_name": im["file_name"],
            "width": int(im["width"]),
            "height": int(im["height"]),
            "hands": [],      # list of {bbox:[x1,y1,x2,y2], kpts:[[x,y,v]x21], is_right:0/1}
            "devices": [],    # list of [x1,y1,x2,y2]
            "has_person": False,
            "hard_neg_obj": False,
            "neg_boxes": [],  # real food/croissant/cup/laptop/book boxes for Stage-2 negative crops
        }

    for ann in inst["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        iid = int(ann["image_id"])
        if iid not in images:
            continue
        cid = int(ann["category_id"])
        x, y, bw, bh = [float(v) for v in ann["bbox"]]
        if bw < 6 or bh < 6:
            continue
        box = [x, y, x + bw, y + bh]
        if cid == 1:
            images[iid]["has_person"] = True
        elif cid in COCO_DEVICE_CAT_IDS:
            images[iid]["devices"].append(box)
        elif cid in COCO_HARD_NEG_CAT_IDS:
            images[iid]["hard_neg_obj"] = True
            if len(images[iid]["neg_boxes"]) < 4 and bw >= 24 and bh >= 24:
                images[iid]["neg_boxes"].append(box)

    for ann in wb["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        iid = int(ann["image_id"])
        if iid not in images:
            continue
        images[iid]["has_person"] = True
        for prefix, is_r in [("lefthand", 0), ("righthand", 1)]:
            if not ann.get(f"{prefix}_valid", False):
                continue
            hb = ann.get(f"{prefix}_box", None)
            hk = ann.get(f"{prefix}_kpts", None)
            if not hb or not hk or len(hk) < 63:
                continue
            x, y, bw, bh = [float(v) for v in hb]
            if bw < 8 or bh < 8:
                continue
            kpts = np.array(hk, dtype=np.float32).reshape(21, 3)
            vis_n = int(np.sum(kpts[:, 2] > 0))
            if vis_n < 5:
                continue
            # Refine box around union of annotated box + visible keypoints so fingertips are never clipped!
            vk = kpts[kpts[:, 2] > 0, :2]
            x1 = min(x, float(vk[:, 0].min()))
            y1 = min(y, float(vk[:, 1].min()))
            x2 = max(x + bw, float(vk[:, 0].max()))
            y2 = max(y + bh, float(vk[:, 1].max()))
            images[iid]["hands"].append({
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "kpts": [[round(float(a), 1), round(float(b), 1), int(c > 0)] for a, b, c in kpts],
                "is_right": is_r,
                "vis_count": vis_n,
            })

    pos_hand_imgs = []
    pos_device_only_imgs = []
    clean_neg_imgs = []

    for iid, rec in images.items():
        if not (img_dir / rec["file_name"]).exists():
            continue
        if len(rec["hands"]) > 0:
            pos_hand_imgs.append(rec)
        elif len(rec["devices"]) > 0 and not rec["has_person"]:
            pos_device_only_imgs.append(rec)
        elif not rec["has_person"]:
            clean_neg_imgs.append(rec)

    # Prioritize hard negative scenes containing food/croissants/cups/laptops/books/desks first
    clean_neg_imgs.sort(key=lambda r: (0 if r["hard_neg_obj"] else 1, r["id"]))

    summary = {
        "pos_hand_imgs": pos_hand_imgs,
        "pos_device_only_imgs": pos_device_only_imgs,
        "clean_neg_imgs": clean_neg_imgs,
    }
    log_hb(
        f"Indexed {img_dir.name}: hand_imgs={len(pos_hand_imgs)}, "
        f"standalone_device_imgs={len(pos_device_only_imgs)}, clean_neg_imgs={len(clean_neg_imgs)}"
    )
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(summary), encoding="utf-8")
    return summary


# ==============================================================================
# OFFLINE 3D TEACHER DISTILLATION FOR REAL WILD COCO-WHOLEBODY HAND CROPS
# ==============================================================================

def _compute_hand_device_mechanics(
    hand_kpts_px: np.ndarray,
    hand_bbox: List[float],
    devices: List[List[float]],
) -> Optional[DeviceMechanicsSpec]:
    """If a real wild COCO hand holds/touches a COCO `cell phone/remote/mouse`, compute physical CoM spec!"""
    if not devices:
        return None
    hx1, hy1, hx2, hy2 = hand_bbox
    hcx, hcy = 0.5 * (hx1 + hx2), 0.5 * (hy1 + hy2)
    hspan = max(hx2 - hx1, hy2 - hy1, 16.0)

    best_dev = None
    best_dist = 1e9
    for db in devices:
        dx1, dy1, dx2, dy2 = db
        # Check expanded proximity / overlap with hand
        pad = 0.35 * hspan
        if dx2 < hx1 - pad or dx1 > hx2 + pad or dy2 < hy1 - pad or dy1 > hy2 + pad:
            continue
        dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
        d = math.hypot(dcx - hcx, dcy - hcy)
        if d < best_dist:
            best_dist = d
            best_dev = db
    if best_dev is None:
        return None

    dx1, dy1, dx2, dy2 = best_dev
    dw, dh = max(dx2 - dx1, 8.0), max(dy2 - dy1, 8.0)
    dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
    is_landscape = dw > 1.18 * dh

    vis = hand_kpts_px[:, 2] > 0
    palm_ids = [i for i in (0, 2, 5, 9, 13, 17) if vis[i]]
    if len(palm_ids) >= 3:
        gcx = float(np.mean(hand_kpts_px[palm_ids, 0]))
        gcy = float(np.mean(hand_kpts_px[palm_ids, 1]))
    else:
        gcx, gcy = hcx, hcy

    if is_landscape:
        overhang = abs(dcx - gcx) / dw
        width_ratio = np.clip(dh / max(hspan * 0.65, 12.0), 0.55, 1.55)
        aspect = np.clip(dw / dh, 1.25, 2.50)
    else:
        # Positive when device CoM sits above grip center (gcy > dcy in image pixels!)
        overhang = (gcy - dcy) / dh
        width_ratio = np.clip(dw / max(hspan * 0.65, 12.0), 0.55, 1.55)
        aspect = np.clip(dh / dw, 1.25, 2.50)

    return DeviceMechanicsSpec(
        mass_g=200.0,
        overhang_ratio=float(np.clip(overhang, -0.48, 0.50)),
        width_ratio=float(width_ratio),
        aspect_ratio=float(aspect),
        is_landscape=bool(is_landscape),
    )


_MP_WORKER_DET = None
_MP_WORKER_MOD = None


def _init_distill_worker(task_path_str: str) -> None:
    global _MP_WORKER_DET, _MP_WORKER_MOD
    if not task_path_str:
        return
    try:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore

        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path_str),
            num_hands=1,
            min_hand_detection_confidence=0.20,
            min_hand_presence_confidence=0.20,
        )
        _MP_WORKER_DET = mp_vision.HandLandmarker.create_from_options(opts)
        _MP_WORKER_MOD = mp
    except Exception:
        _MP_WORKER_DET = None
        _MP_WORKER_MOD = None


def _distill_image_worker(job: Tuple[Dict[str, Any], str, str, int, bool]) -> List[Dict[str, Any]]:
    rec, coco_dir_str, out_dir_str, base_idx, is_val = job
    BASE_SAVE_SIZE = 320
    BASE_EXPAND = 2.25
    min_vis = 6 if len(rec["devices"]) > 0 else 12
    valid_hands = [h for h in rec["hands"] if h["vis_count"] >= min_vis]
    if not valid_hands:
        return []
    bgr = cv2.imread(str(Path(coco_dir_str) / rec["file_name"]), cv2.IMREAD_COLOR)
    if bgr is None:
        return []
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out_dir = Path(out_dir_str)
    results: List[Dict[str, Any]] = []

    for h_idx, h_ann in enumerate(valid_hands):
        hb = tuple(float(v) for v in h_ann["bbox"])
        if max(hb[2] - hb[0], hb[3] - hb[1]) < 18.0:
            continue
        crop_rgb, cmeta = extract_hand_context_crop(rgb, hb, out_size=BASE_SAVE_SIZE, expand=BASE_EXPAND)
        kpts_orig = np.array(h_ann["kpts"], dtype=np.float32)
        uv_crop = np.zeros((21, 2), dtype=np.float32)
        uv_crop[:, 0] = (kpts_orig[:, 0] - cmeta["x0"]) / max(cmeta["side"], 1.0)
        uv_crop[:, 1] = (kpts_orig[:, 1] - cmeta["y0"]) / max(cmeta["side"], 1.0)
        vis = (
            (kpts_orig[:, 2] > 0)
            & (uv_crop[:, 0] >= 0.0) & (uv_crop[:, 0] <= 1.0)
            & (uv_crop[:, 1] >= 0.0) & (uv_crop[:, 1] <= 1.0)
        ).astype(np.float32)
        if int(vis.sum()) < min_vis:
            continue

        is_r = float(h_ann["is_right"])
        handed_str = "right" if is_r > 0.5 else "left"
        dev_spec = _compute_hand_device_mechanics(kpts_orig, h_ann["bbox"], rec["devices"])

        has_3d, has_ergo, has_com = 0.0, 0.0, 0.0
        xyz_norm = np.zeros((21, 3), dtype=np.float32)
        sc_vec = np.zeros(6, dtype=np.float32)
        mvc_vec = np.zeros(6, dtype=np.float32)
        st_vec = np.zeros(21, dtype=np.float32)

        if _MP_WORKER_DET is not None and _MP_WORKER_MOD is not None:
            mp_img = _MP_WORKER_MOD.Image(image_format=_MP_WORKER_MOD.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb))
            res = _MP_WORKER_DET.detect(mp_img)
            if res.hand_landmarks and res.hand_world_landmarks:
                t_uv = np.array([[lm.x, lm.y] for lm in res.hand_landmarks[0]], dtype=np.float32)
                v_bool = vis > 0.5
                mean_2d_diff = float(np.mean(np.linalg.norm(t_uv[v_bool] - uv_crop[v_bool], axis=-1)))
                if mean_2d_diff <= 0.068:
                    # NEVER overwrite invisible human GT keypoints with teacher pseudo-labels on validation splits!
                    if (not is_val) and mean_2d_diff <= 0.048 and int(vis.sum()) < 21:
                        in_b = (t_uv[:, 0] >= 0.0) & (t_uv[:, 0] <= 1.0) & (t_uv[:, 1] >= 0.0) & (t_uv[:, 1] <= 1.0)
                        fill = (~v_bool) & in_b
                        uv_crop[fill] = t_uv[fill]
                        vis[fill] = 0.85
                    w_xyz = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]], dtype=np.float32)
                    ok_3d, _ = check_hand_skeleton_sanity(w_xyz, handedness=handed_str)
                    if ok_3d:
                        xyz_norm = normalize_hand_3d(w_xyz)
                        ev = evaluate_hand_ergonomics(w_xyz, handedness=handed_str, device_spec=dev_spec)
                        sc_vec = ev.as_score_vector()
                        mvc_vec = ev.muscle_group_mvc
                        st_vec = ev.joint_strain
                        has_3d = 1.0
                        has_ergo = 1.0
                        if dev_spec is not None:
                            has_com = 1.0

        fname = f"pos_{base_idx:06d}_{h_idx}.jpg"
        cv2.imwrite(str(out_dir / fname), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        results.append({
            "fname": fname,
            "uv": np.clip(uv_crop, 0.0, 1.0),
            "vis": vis,
            "is_r": is_r,
            "has_3d": has_3d,
            "has_ergo": has_ergo,
            "has_com": has_com,
            "xyz": xyz_norm,
            "sc": sc_vec,
            "mvc": mvc_vec,
            "st": st_vec,
        })
    return results


def distill_wild_coco_crops_offline(
    coco_index: Dict[str, Any],
    coco_img_dir: Path,
    out_crop_dir: Path,
    max_crops: int = 65000,
    use_3d_teacher: bool = True,
    is_val: bool = False,
) -> Path:
    """Multi-core parallel extraction of 320x320 wild COCO-WholeBody crops + 3D/MyoHand %MVC distillation."""
    import multiprocessing as mp_proc

    meta_npz = out_crop_dir / "wild_crops_meta.npz"
    if meta_npz.exists() and meta_npz.stat().st_size > 50_000:
        log_hb(f"Found pre-distilled wild crops at {meta_npz}")
        return meta_npz

    out_crop_dir.mkdir(parents=True, exist_ok=True)
    pos_imgs = coco_index["pos_hand_imgs"]
    phone_holding = [r for r in pos_imgs if len(r["devices"]) > 0]
    other_hands = [r for r in pos_imgs if len(r["devices"]) == 0]
    ordered_imgs = phone_holding + other_hands

    task_path_str = ""
    if use_3d_teacher:
        try:
            task_path = out_crop_dir.parent / "teacher_hand_landmarker.task"
            if not task_path.exists():
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                    str(task_path),
                )
            task_path_str = str(task_path)
        except Exception as exc:
            log_hb(f"Offline 3D teacher download skipped ({exc}); using 2D human annotations.")

    fnames: List[str] = []
    kpts_2d_list: List[np.ndarray] = []
    joint_vis_list: List[np.ndarray] = []
    is_right_list: List[float] = []
    has_3d_list: List[float] = []
    has_ergo_list: List[float] = []
    has_com_list: List[float] = []
    joints_3d_list: List[np.ndarray] = []
    scores_list: List[np.ndarray] = []
    mvc_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    hand_pres_list: List[float] = []

    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    jobs = [(rec, str(coco_img_dir), str(out_crop_dir), i, is_val) for i, rec in enumerate(ordered_imgs)]
    log_hb(f"Distilling up to {max_crops} real wild COCO-WholeBody crops across {n_workers} CPU workers...")

    crop_count = 0
    teacher_3d_hits = 0
    phone_com_hits = 0
    t_last = time.time()

    ctx = mp_proc.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_distill_worker, initargs=(task_path_str,)) as pool:
        for res_batch in pool.imap_unordered(_distill_image_worker, jobs, chunksize=24):
            for item in res_batch:
                if crop_count >= max_crops:
                    break
                fnames.append(item["fname"])
                kpts_2d_list.append(item["uv"])
                joint_vis_list.append(item["vis"])
                is_right_list.append(item["is_r"])
                has_3d_list.append(item["has_3d"])
                has_ergo_list.append(item["has_ergo"])
                has_com_list.append(item["has_com"])
                joints_3d_list.append(item["xyz"])
                scores_list.append(item["sc"])
                mvc_list.append(item["mvc"])
                strain_list.append(item["st"])
                hand_pres_list.append(1.0)
                crop_count += 1
                if item["has_3d"] > 0.5:
                    teacher_3d_hits += 1
                if item["has_com"] > 0.5:
                    phone_com_hits += 1
            if time.time() - t_last >= 18.0:
                log_hb(
                    f"[Heartbeat] Distilled wild COCO crops: {crop_count}/{max_crops} | "
                    f"3D_verified={teacher_3d_hits} | real_phone_CoM={phone_com_hits}"
                )
                t_last = time.time()
            if crop_count >= max_crops:
                pool.terminate()
                break

    # Extract ~22% real open-world negative crops (croissants/food/cups/laptops + standalone phones!)
    BASE_SAVE_SIZE = 320
    neg_target = max(1000, int(crop_count * 0.22))
    neg_added = 0
    neg_sources = coco_index["pos_device_only_imgs"] + coco_index["clean_neg_imgs"]
    rng_neg = np.random.default_rng(42)

    for rec in neg_sources:
        if neg_added >= neg_target:
            break
        img_p = coco_img_dir / rec["file_name"]
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        cand_boxes = rec["devices"] + rec["neg_boxes"]
        if cand_boxes:
            nb = cand_boxes[0]
            crop_rgb, _ = extract_hand_context_crop(
                rgb, (nb[0], nb[1], nb[2], nb[3]), out_size=BASE_SAVE_SIZE, expand=float(rng_neg.uniform(1.3, 2.0))
            )
        else:
            side = float(rng_neg.uniform(0.35, 0.85)) * min(w, h)
            cx = float(rng_neg.uniform(0.25, 0.75)) * w
            cy = float(rng_neg.uniform(0.25, 0.75)) * h
            crop_rgb, _ = extract_hand_context_crop(
                rgb, (cx - side * 0.5, cy - side * 0.5, cx + side * 0.5, cy + side * 0.5),
                out_size=BASE_SAVE_SIZE, expand=1.0,
            )

        fname = f"neg_{neg_added:06d}.jpg"
        cv2.imwrite(str(out_crop_dir / fname), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        fnames.append(fname)
        kpts_2d_list.append(np.full((21, 2), 0.5, dtype=np.float32))
        joint_vis_list.append(np.zeros(21, dtype=np.float32))
        is_right_list.append(1.0)
        has_3d_list.append(0.0)
        has_ergo_list.append(0.0)
        has_com_list.append(0.0)
        joints_3d_list.append(np.zeros((21, 3), dtype=np.float32))
        scores_list.append(np.zeros(6, dtype=np.float32))
        mvc_list.append(np.zeros(6, dtype=np.float32))
        strain_list.append(np.zeros(21, dtype=np.float32))
        hand_pres_list.append(0.0)
        neg_added += 1

        if time.time() - t_last >= 18.0:
            log_hb(f"[Heartbeat] Extracting real open-world negative crops: {neg_added}/{neg_target}")
            t_last = time.time()

    np.savez_compressed(
        meta_npz,
        fnames=np.array(fnames),
        joints_2d=np.stack(kpts_2d_list, axis=0),
        joint_vis=np.stack(joint_vis_list, axis=0),
        is_right=np.array(is_right_list, dtype=np.float32),
        has_3d_label=np.array(has_3d_list, dtype=np.float32),
        has_ergo_label=np.array(has_ergo_list, dtype=np.float32),
        has_com_label=np.array(has_com_list, dtype=np.float32),
        joints_3d=np.stack(joints_3d_list, axis=0),
        scores=np.stack(scores_list, axis=0),
        muscle_mvc=np.stack(mvc_list, axis=0),
        joint_strain=np.stack(strain_list, axis=0),
        hand_presence=np.array(hand_pres_list, dtype=np.float32),
    )
    log_hb(
        f"Saved {meta_npz}: pos_crops={crop_count}, neg_crops={neg_added}, "
        f"3D_distilled={teacher_3d_hits}, real_phone_CoM={phone_com_hits}"
    )
    return meta_npz


# ==============================================================================
# DATASETS FOR STAGE-1 DETECTOR & STAGE-2 BIOMECHANICS
# ==============================================================================

class WildDistilledCropDataset(Dataset):
    """Real In-The-Wild COCO-WholeBody + Distilled 3D/MyoHand + Real Open-World Negative Crop Dataset."""

    def __init__(self, crop_dir: Path, is_train: bool = True, out_size: int = POSE_IMG_SIZE) -> None:
        super().__init__()
        self.crop_dir = crop_dir
        self.is_train = is_train
        self.out_size = out_size
        d = np.load(crop_dir / "wild_crops_meta.npz", allow_pickle=False)
        self.fnames = d["fnames"]
        self.joints_2d = d["joints_2d"]
        self.joint_vis = d["joint_vis"]
        self.is_right = d["is_right"]
        self.has_3d = d["has_3d_label"]
        self.has_ergo = d["has_ergo_label"]
        self.has_com = d["has_com_label"]
        self.joints_3d = d["joints_3d"]
        self.scores = d["scores"]
        self.mvc = d["muscle_mvc"]
        self.strain = d["joint_strain"]
        self.presence = d["hand_presence"]

        self.color_aug = transforms.Compose([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.22, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
        ])
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.fnames)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_p = self.crop_dir / str(self.fnames[idx])
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            rgb = np.zeros((320, 320, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        uv_px = self.joints_2d[idx].copy() * np.array([float(w), float(h)], dtype=np.float32)
        vis = self.joint_vis[idx].copy()
        xyz = self.joints_3d[idx].copy()
        is_r = float(self.is_right[idx])
        pres = float(self.presence[idx])

        rng = np.random.default_rng() if self.is_train else np.random.default_rng(700000 + idx)

        if self.is_train and float(rng.random()) < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            uv_px[:, 0] = (w - 1.0) - uv_px[:, 0]
            xyz[:, 0] = -xyz[:, 0]
            is_r = 1.0 - is_r

        # Base crop was saved at 2.25x expand (320x320); zoom by ~2.25/1.80 = 1.25x -> 1.80x canonical expand!
        if self.is_train:
            zoom = float(rng.uniform(0.96, 1.56)) * (self.out_size / float(w))
            rot = float(rng.uniform(-42.0, 42.0))
            tx = float(rng.uniform(-0.10, 0.10)) * self.out_size
            ty = float(rng.uniform(-0.10, 0.10)) * self.out_size
        else:
            zoom = (2.25 / INFERENCE_CROP_EXPAND) * (self.out_size / float(w))
            rot, tx, ty = 0.0, 0.0, 0.0

        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot, zoom)
        M[0, 2] += (self.out_size * 0.5 - w * 0.5) + tx
        M[1, 2] += (self.out_size * 0.5 - h * 0.5) + ty
        warped = cv2.warpAffine(rgb, M, (self.out_size, self.out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        presence_valid = 1.0
        has_valid_kpts = 1.0 if pres > 0.5 else 0.0
        if pres > 0.5:
            ones = np.ones((21, 1), dtype=np.float32)
            uv_w = (np.concatenate([uv_px, ones], axis=1) @ M.T).astype(np.float32)
            in_b = (uv_w[:, 0] >= 0.0) & (uv_w[:, 0] <= float(self.out_size)) & (uv_w[:, 1] >= 0.0) & (uv_w[:, 1] <= float(self.out_size))
            vis_aug = vis * in_b.astype(np.float32)

            # Never silently flip a real positive hand crop to hand_presence=0.0 when jitter pushes joints outside!
            if int((vis_aug > 0.4).sum()) < 5:
                zoom_fb = (2.25 / INFERENCE_CROP_EXPAND) * (self.out_size / float(w))
                M_fb = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, zoom_fb)
                M_fb[0, 2] += self.out_size * 0.5 - w * 0.5
                M_fb[1, 2] += self.out_size * 0.5 - h * 0.5
                warped = cv2.warpAffine(rgb, M_fb, (self.out_size, self.out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                uv_w = (np.concatenate([uv_px, ones], axis=1) @ M_fb.T).astype(np.float32)
                in_b = (uv_w[:, 0] >= 0.0) & (uv_w[:, 0] <= float(self.out_size)) & (uv_w[:, 1] >= 0.0) & (uv_w[:, 1] <= float(self.out_size))
                vis_aug = vis * in_b.astype(np.float32)
                rot = 0.0

            vis = vis_aug
            if int((vis > 0.4).sum()) < 5:
                # Still ambiguous -> mask out presence/pose loss rather than inverting ground truth to 0.0
                presence_valid = 0.0
                has_valid_kpts = 0.0
                vis[:] = 0.0
            uv_norm = np.clip(uv_w / float(self.out_size), 0.0, 1.0).astype(np.float32)
            rad = math.radians(-rot)
            c, s = math.cos(rad), math.sin(rad)
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            xyz = (xyz @ rz.T).astype(np.float32)
        else:
            uv_norm = np.full((21, 2), 0.5, dtype=np.float32)
            vis[:] = 0.0

        if self.is_train:
            warped = _apply_wild_camera_aug(warped, rng)
            pil_img = self.color_aug(Image.fromarray(warped))
        else:
            pil_img = Image.fromarray(warped)

        p_mask = has_valid_kpts
        return {
            "image": self.to_tensor(pil_img),
            "scores": torch.from_numpy(self.scores[idx].copy()),
            "muscle_mvc": torch.from_numpy(self.mvc[idx].copy()),
            "has_com_label": torch.tensor(float(self.has_com[idx]) * p_mask, dtype=torch.float32),
            "has_3d_label": torch.tensor(float(self.has_3d[idx]) * p_mask, dtype=torch.float32),
            "has_ergo_label": torch.tensor(float(self.has_ergo[idx]) * p_mask, dtype=torch.float32),
            "has_handedness": torch.tensor(p_mask, dtype=torch.float32),
            "hand_presence": torch.tensor(pres, dtype=torch.float32),
            "presence_valid": torch.tensor(presence_valid, dtype=torch.float32),
            "is_right": torch.tensor(is_r, dtype=torch.float32),
            "joint_strain": torch.from_numpy(self.strain[idx].copy()),
            "joints_3d": torch.from_numpy(xyz),
            "joints_2d": torch.from_numpy(uv_norm),
            "joint_vis": torch.from_numpy(vis.astype(np.float32)),
        }


class YOHOMultiSourceDetectorDataset(Dataset):
    """Multi-scale Open-World Detector Dataset (`hand` + `device` + 35k+ real negatives + macro close-ups)."""

    def __init__(
        self,
        coco_index: Dict[str, Any],
        coco_img_dir: Path,
        freihand_root: Optional[Path] = None,
        is_train: bool = True,
        det_size: int = DET_IMG_SIZE,
        max_neg_imgs: int = 32000,
        macro_freihand_samples: int = 18000,
    ) -> None:
        super().__init__()
        self.coco_img_dir = coco_img_dir
        self.det_size = det_size
        self.is_train = is_train

        self.entries: List[Tuple[str, Any]] = []
        for r in coco_index["pos_hand_imgs"]:
            self.entries.append(("coco", r))
            # Duplicate real phone-holding photos so device+hand co-occurrence gets strong weight
            if is_train and len(r["devices"]) > 0:
                self.entries.append(("coco_zoom", r))
        for r in coco_index["pos_device_only_imgs"]:
            self.entries.append(("coco", r))
        for r in coco_index["clean_neg_imgs"][:max_neg_imgs]:
            self.entries.append(("coco_neg", r))

        # Add FreiHAND + 3D-perspective phone macro close-ups so 50%-95% frame close-ups detect cleanly!
        self.fh_rgb_dir: Optional[Path] = None
        self.fh_pad_w = 8
        self.fh_uv: Optional[np.ndarray] = None
        self.fh_xyz: Optional[np.ndarray] = None
        self.fh_sc: Optional[np.ndarray] = None
        self.fh_mvc: Optional[np.ndarray] = None
        self.fh_st: Optional[np.ndarray] = None

        if freihand_root is not None and (freihand_root / "training_xyz.json").exists():
            cache = build_or_load_ergonomics_cache(freihand_root)
            self.fh_rgb_dir = freihand_root / "training" / "rgb"
            self.fh_uv = cache["joints_2d_px"]
            self.fh_xyz = cache["joints_3d_norm"]
            self.fh_sc = cache["scores"]
            self.fh_mvc = cache["muscle_mvc"]
            self.fh_st = cache["joint_strain"]
            n_unique = len(self.fh_sc)
            from src.dataset import split_freihand_pose_ids
            pids = split_freihand_pose_ids(n_unique, "train" if is_train else "val")
            step = max(1, (len(pids) * (2 if is_train else 1)) // max(macro_freihand_samples, 1))
            fh_list = []
            for v in ((0, 1) if is_train else (0,)):
                for pid in pids:
                    fh_list.append((v * n_unique + pid, pid))
            for item in fh_list[::step][:macro_freihand_samples]:
                self.entries.append(("freihand_macro", item))

        self.color_aug = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.22, hue=0.03)
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.entries)

    def _macro_zoom_coco(
        self,
        rgb: np.ndarray,
        boxes: List[List[float]],
        labels: List[int],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, List[List[float]], List[int]]:
        """Zoom around a target hand/device so small COCO hands also appear at 40%-90% macro scale!"""
        if not boxes:
            return rgb, boxes, labels
        h, w = rgb.shape[:2]
        anchor = boxes[int(rng.integers(0, len(boxes)))]
        ax1, ay1, ax2, ay2 = anchor
        aspan = max(ax2 - ax1, ay2 - ay1, 24.0)
        # Desired hand size = 35%..85% of crop window -> crop window = 1.18..2.85 * aspan
        win = min(float(max(h, w)), aspan * float(rng.uniform(1.22, 2.85)))
        cx = 0.5 * (ax1 + ax2) + float(rng.uniform(-0.18, 0.18)) * win
        cy = 0.5 * (ay1 + ay2) + float(rng.uniform(-0.18, 0.18)) * win
        x0 = float(np.clip(cx - 0.5 * win, 0.0, max(0.0, w - win)))
        y0 = float(np.clip(cy - 0.5 * win, 0.0, max(0.0, h - win)))
        x1c = min(float(w), x0 + win)
        y1c = min(float(h), y0 + win)
        if x1c - x0 < 32 or y1c - y0 < 32:
            return rgb, boxes, labels

        ix0, iy0, ix1, iy1 = int(round(x0)), int(round(y0)), int(round(x1c)), int(round(y1c))
        sub = rgb[iy0:iy1, ix0:ix1].copy()
        new_b: List[List[float]] = []
        new_l: List[int] = []
        for b, lab in zip(boxes, labels):
            bx1 = max(0.0, b[0] - ix0)
            by1 = max(0.0, b[1] - iy0)
            bx2 = min(float(ix1 - ix0), b[2] - ix0)
            by2 = min(float(iy1 - iy0), b[3] - iy0)
            orig_area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
            new_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if (bx2 - bx1) >= 8.0 and (by2 - by1) >= 8.0 and (new_area / orig_area) >= 0.35:
                new_b.append([bx1, by1, bx2, by2])
                new_l.append(lab)
        return sub, new_b, new_l

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kind, payload = self.entries[idx]
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(900000 + idx)

        boxes: List[List[float]] = []
        labels: List[int] = []

        if kind == "freihand_macro" and self.fh_rgb_dir is not None:
            img_id, pid = payload
            p = self.fh_rgb_dir / f"{img_id:08d}.jpg"
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((224, 224, 3), dtype=np.uint8)
            assert self.fh_uv is not None and self.fh_xyz is not None and self.fh_sc is not None
            assert self.fh_mvc is not None and self.fh_st is not None
            uv = self.fh_uv[pid].copy()
            xyz = self.fh_xyz[pid].copy()
            h, w = rgb.shape[:2]

            if self.is_train:
                ang = float(rng.uniform(-45.0, 45.0))
                sc = float(rng.uniform(0.50, 1.12))
                tx = float(rng.uniform(-0.18, 0.18)) * w
                ty = float(rng.uniform(-0.18, 0.18)) * h
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
                M[0, 2] += tx
                M[1, 2] += ty
                rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                uv = (np.concatenate([uv, np.ones((21, 1), dtype=np.float32)], axis=1) @ M.T).astype(np.float32)

            in_f = (uv[:, 0] >= 0) & (uv[:, 0] <= w) & (uv[:, 1] >= 0) & (uv[:, 1] <= h)
            if int(in_f.sum()) >= 8:
                vk = uv[in_f]
                span = max(float(vk[:, 0].max() - vk[:, 0].min()), float(vk[:, 1].max() - vk[:, 1].min()), 16.0)
                pad = 0.10 * span
                hx1 = float(np.clip(vk[:, 0].min() - pad, 0.0, w))
                hy1 = float(np.clip(vk[:, 1].min() - pad, 0.0, h))
                hx2 = float(np.clip(vk[:, 0].max() + pad, 0.0, w))
                hy2 = float(np.clip(vk[:, 1].max() + pad, 0.0, h))
                if (hx2 - hx1) >= 10 and (hy2 - hy1) >= 10:
                    boxes.append([hx1, hy1, hx2, hy2])
                    labels.append(0)  # hand

                if float(rng.random()) < 0.72:
                    rgb, _, _, _, _, pbox = apply_synthetic_phone_occlusion_v1(
                        rgb, uv, xyz, self.fh_sc[pid], self.fh_mvc[pid], self.fh_st[pid], rng=rng
                    )
                    if pbox is not None and (pbox[2] - pbox[0]) >= 12 and (pbox[3] - pbox[1]) >= 12:
                        boxes.append([pbox[0], pbox[1], pbox[2], pbox[3]])
                        labels.append(1)  # device
        else:
            rec = payload
            img_p = self.coco_img_dir / rec["file_name"]
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((384, 384, 3), dtype=np.uint8)
            for h_ann in rec["hands"]:
                boxes.append(list(h_ann["bbox"]))
                labels.append(0)
            for db in rec["devices"]:
                boxes.append(list(db))
                labels.append(1)

            if self.is_train and (kind == "coco_zoom" or (boxes and float(rng.random()) < 0.35)):
                rgb, boxes, labels = self._macro_zoom_coco(rgb, boxes, labels, rng)

        # Random horizontal flip
        if self.is_train and float(rng.random()) < 0.5:
            h, w = rgb.shape[:2]
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

        lb_rgb, meta = letterbox_for_detector(rgb, det_size=self.det_size)
        det_sz = meta["det_size"]
        sc_m, px_m, py_m = meta["scale"], meta["pad_x"], meta["pad_y"]

        norm_boxes: List[List[float]] = []
        valid_labels: List[int] = []
        for b, lab in zip(boxes, labels):
            nx1 = float(np.clip((b[0] * sc_m + px_m) / det_sz, 0.0, 1.0))
            ny1 = float(np.clip((b[1] * sc_m + py_m) / det_sz, 0.0, 1.0))
            nx2 = float(np.clip((b[2] * sc_m + px_m) / det_sz, 0.0, 1.0))
            ny2 = float(np.clip((b[3] * sc_m + py_m) / det_sz, 0.0, 1.0))
            if (nx2 - nx1) * det_sz >= 5.0 and (ny2 - ny1) * det_sz >= 5.0:
                norm_boxes.append([nx1, ny1, nx2, ny2])
                valid_labels.append(lab)

        pil_img = self.color_aug(Image.fromarray(lb_rgb)) if self.is_train else Image.fromarray(lb_rgb)
        img_t = self.to_tensor(pil_img)
        b_t = torch.tensor(norm_boxes, dtype=torch.float32) if norm_boxes else torch.zeros((0, 4), dtype=torch.float32)
        l_t = torch.tensor(valid_labels, dtype=torch.long) if valid_labels else torch.zeros((0,), dtype=torch.long)
        return img_t, b_t, l_t


def det_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    labels = [b[2] for b in batch]
    return imgs, boxes, labels


# ==============================================================================
# TRAINING LOOPS WITH FOREGROUND 20s HEARTBEATS
# ==============================================================================

def _compute_ap_from_matches(scores_list: List[float], tp_list: List[int], total_gt: int) -> float:
    """Compute VOC/COCO-style all-point interpolated AP50 from confidence-sorted 1-to-1 TP/FP matches."""
    if total_gt <= 0 or not scores_list:
        return 0.0
    order = np.argsort(-np.asarray(scores_list, dtype=np.float64))
    tps = np.asarray(tp_list, dtype=np.float64)[order]
    fps = 1.0 - tps
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    rec = tp_cum / float(total_gt)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_detector(
    model: YOHODetectorNet,
    val_loader: DataLoader,
    criterion: YOHODetectorLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    hand_thresh: float = 0.34,
    device_thresh: float = 0.30,
    nms_iou: float = 0.45,
    match_iou: float = 0.50,
    max_hands: int = 2,
    max_devices: int = 3,
) -> Dict[str, float]:
    """Deployment-faithful detector evaluation: exact NMS + max-K cap + 1-to-1 IoU>=0.50 + AP50/Precision."""
    from src.detector import decode_detector_outputs

    model.eval()
    grid_norm = (model.grid_centers_px / float(model.img_size)).to(device)
    det_sz = float(model.img_size)
    unit_meta = {
        "orig_w": det_sz,
        "orig_h": det_sz,
        "scale": 1.0,
        "pad_x": 0.0,
        "pad_y": 0.0,
        "det_size": det_sz,
    }

    total_loss_w = 0.0
    total_samples = 0
    neg_imgs = 0
    neg_clean = 0

    gt_counts = {0: 0, 1: 0}
    tp_counts = {0: 0, 1: 0}
    fp_counts = {0: 0, 1: 0}
    ap_scores: Dict[int, List[float]] = {0: [], 1: []}
    ap_tps: Dict[int, List[int]] = {0: [], 1: []}

    for imgs, gt_b_list, gt_l_list in val_loader:
        bsz = int(imgs.shape[0])
        imgs = imgs.to(device, non_blocking=True)
        gt_b_dev = [b.to(device) for b in gt_b_list]
        gt_l_dev = [l.to(device) for l in gt_l_list]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            cls_logits, pred_boxes = model.forward_raw(imgs)
            losses = criterion(cls_logits, pred_boxes, gt_b_dev, gt_l_dev, grid_norm)
            raw_dets = model(imgs)
        total_loss_w += float(losses["total"].item()) * bsz
        total_samples += bsz

        dets_np = raw_dets.float().cpu().numpy()
        for b in range(bsz):
            gb = gt_b_list[b].float().numpy() * det_sz
            gl = gt_l_list[b].long().numpy()
            pred_hands, pred_devs = decode_detector_outputs(
                dets_np[b],
                unit_meta,
                hand_thresh=hand_thresh,
                device_thresh=device_thresh,
                nms_iou=nms_iou,
                max_hands=max_hands,
                max_devices=max_devices,
            )
            if gb.shape[0] == 0:
                neg_imgs += 1
                if len(pred_hands) == 0 and len(pred_devs) == 0:
                    neg_clean += 1

            for cls_id, preds in ((0, pred_hands), (1, pred_devs)):
                c_gt = gb[gl == cls_id] if gb.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
                gt_counts[cls_id] += int(c_gt.shape[0])
                matched = np.zeros(c_gt.shape[0], dtype=bool)

                # Strict confidence-sorted 1-to-1 greedy matching (positive-image FPs penalized!)
                preds_sorted = sorted(preds, key=lambda d: -d["score"])
                for p in preds_sorted:
                    pb = np.asarray(p["bbox"], dtype=np.float32)
                    sc = float(p["score"])
                    best_iou = 0.0
                    best_j = -1
                    for j in range(c_gt.shape[0]):
                        if matched[j]:
                            continue
                        ix1 = max(float(pb[0]), float(c_gt[j, 0]))
                        iy1 = max(float(pb[1]), float(c_gt[j, 1]))
                        ix2 = min(float(pb[2]), float(c_gt[j, 2]))
                        iy2 = min(float(pb[3]), float(c_gt[j, 3]))
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(0.0, float(pb[2] - pb[0])) * max(0.0, float(pb[3] - pb[1]))
                        a2 = max(0.0, float(c_gt[j, 2] - c_gt[j, 0])) * max(0.0, float(c_gt[j, 3] - c_gt[j, 1]))
                        iou = inter / (a1 + a2 - inter + 1e-7)
                        if iou > best_iou:
                            best_iou = iou
                            best_j = j
                    if best_j >= 0 and best_iou >= match_iou:
                        matched[best_j] = True
                        tp_counts[cls_id] += 1
                        ap_scores[cls_id].append(sc)
                        ap_tps[cls_id].append(1)
                    else:
                        fp_counts[cls_id] += 1
                        ap_scores[cls_id].append(sc)
                        ap_tps[cls_id].append(0)

    def _cls_stats(cid: int) -> Tuple[float, float, float, float]:
        rec = tp_counts[cid] / max(gt_counts[cid], 1)
        prec = tp_counts[cid] / max(tp_counts[cid] + fp_counts[cid], 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
        ap50 = _compute_ap_from_matches(ap_scores[cid], ap_tps[cid], gt_counts[cid])
        return prec, rec, f1, ap50

    h_prec, h_rec, h_f1, h_ap50 = _cls_stats(0)
    d_prec, d_rec, d_f1, d_ap50 = _cls_stats(1)
    return {
        "val_loss": total_loss_w / max(total_samples, 1),
        "hand_precision": round(h_prec, 4),
        "hand_recall": round(h_rec, 4),
        "hand_f1": round(h_f1, 4),
        "hand_ap50": round(h_ap50, 4),
        "device_precision": round(d_prec, 4),
        "device_recall": round(d_rec, 4),
        "device_f1": round(d_f1, 4),
        "device_ap50": round(d_ap50, 4),
        "neg_refusal_rate": round(neg_clean / max(neg_imgs, 1), 4),
    }


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    """Use native BF16 on Ampere+ (sm_80+), and native FP16 Tensor Cores on Turing/Volta (Tesla T4)."""
    if device.type != "cuda":
        return torch.float32
    torch.backends.cudnn.benchmark = True
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def train_stage1_detector(
    train_ds: Dataset,
    val_ds: Dataset,
    output_dir: Path,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    num_workers: int = 8,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    eff_workers = min(6, num_workers, max(1, (os.cpu_count() or 4) - 1)) if num_workers > 0 else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, collate_fn=det_collate_fn,
        persistent_workers=(eff_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"), collate_fn=det_collate_fn,
        persistent_workers=(eff_workers > 0),
    )

    model = YOHODetectorNet(backbone_name=DET_BACKBONE, pretrained=True).to(device)
    criterion = YOHODetectorLoss().to(device)
    grid_norm = (model.grid_centers_px / float(model.img_size)).to(device)

    tot_p, _ = model.count_parameters()
    log_hb(f"[Stage-1 Detector] Params={tot_p/1e6:.2f}M | Train={len(train_ds)} | Val={len(val_ds)} | dtype={amp_dtype}")

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    hd_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr * 0.45}, {"params": hd_params, "lr": lr}],
        weight_decay=1.5e-2,
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup = max(1, int(0.06 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    best_score = -1.0
    best_path = output_dir / "det_best.pt"
    last_path = output_dir / "det_last.pt"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    if last_path.exists():
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
            saved_ep = int(ck.get("epoch", 0))
            if 0 < saved_ep <= epochs:
                model.load_state_dict(ck["model_state_dict"])
                if "optimizer_state_dict" in ck:
                    optimizer.load_state_dict(ck["optimizer_state_dict"])
                if "scheduler_state_dict" in ck:
                    scheduler.load_state_dict(ck["scheduler_state_dict"])
                best_score = float(ck.get("best_score", best_score))
                start_epoch = saved_ep + 1
                log_hb(f"[Stage-1 Detector] Resuming from epoch {saved_ep} (best_score={best_score:.4f})")
        except Exception as exc:
            log_hb(f"[Stage-1 Detector] Fresh start (resume skipped: {exc})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        t_hb = t0
        model.train()
        run_loss = 0.0
        n_b = 0

        for step_idx, (imgs, gt_b_list, gt_l_list) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            gt_b_dev = [b.to(device) for b in gt_b_list]
            gt_l_dev = [l.to(device) for l in gt_l_list]
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                cls_logits, pred_boxes = model.forward_raw(imgs)
                losses = criterion(cls_logits, pred_boxes, gt_b_dev, gt_l_dev, grid_norm)
                loss = losses["total"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                prev_sc = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_sc:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                scheduler.step()

            run_loss += float(loss.item())
            n_b += 1
            now = time.time()
            if now - t_hb >= 18.0:
                log_hb(
                    f"[Det Ep {epoch:02d}/{epochs}] step {step_idx}/{len(train_loader)} | "
                    f"loss={run_loss/n_b:.4f} (qfl={float(losses['qfl']):.3f}, giou={float(losses['giou']):.3f})"
                )
                t_hb = now

        val_m = evaluate_detector(model, val_loader, criterion, device, amp_dtype)
        # Balanced selection score penalizing positive-image FPs via F1/AP50 + strict open-world refusal
        sel_score = 0.44 * val_m["hand_f1"] + 0.26 * val_m["device_f1"] + 0.30 * val_m["neg_refusal_rate"]
        elapsed = time.time() - t0
        log_hb(
            f"[Det Ep {epoch:02d}/{epochs} DONE] train_loss={run_loss/max(n_b,1):.4f} | "
            f"val_loss={val_m['val_loss']:.4f} | hand_F1={val_m['hand_f1']:.3f} (AP50={val_m['hand_ap50']:.3f}) | "
            f"dev_F1={val_m['device_f1']:.3f} (AP50={val_m['device_ap50']:.3f}) | neg_refusal={val_m['neg_refusal_rate']:.3f} ({elapsed:.1f}s)"
        )

        payload = {
            "epoch": epoch,
            "backbone_name": DET_BACKBONE,
            "fpn_dim": model.fpn_dim,
            "img_size": model.img_size,
            "val_metrics": val_m,
            "model_state_dict": model.state_dict(),
        }
        if sel_score >= best_score:
            best_score = sel_score
            torch.save(payload, best_path)
            log_hb(f"  -> Saved new best detector checkpoint ({sel_score:.4f}) to {best_path}")
        resume_payload = {
            **payload,
            "best_score": best_score,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(resume_payload, last_path)

    export_detector_to_onnx(best_path, output_dir / "yoho_det.onnx")
    return best_path


@torch.no_grad()
def evaluate_biomech(
    model: GraspErgonomicsNet,
    val_loader: DataLoader,
    criterion: GraspErgonomicsLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    total_loss_w = 0.0
    total_samples = 0
    all_p_sc, all_t_sc, all_ergo_m = [], [], []
    all_p_mvc, all_t_mvc = [], []
    all_pres_p, all_pres_t, all_pres_v = [], [], []
    j2d_err_sum = 0.0
    j2d_vis_sum = 0.0
    pos_total = 0
    ergo_total = 0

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

        ergo_m = (batch["has_ergo_label"] * pos_mask.float()) > 0.5
        ergo_total += int(ergo_m.sum().item())
        if ergo_m.any():
            all_p_sc.append(out["scores"][ergo_m].float().cpu().numpy())
            all_t_sc.append(batch["scores"][ergo_m].float().cpu().numpy())
            all_p_mvc.append(out["muscle_mvc"][ergo_m].float().cpu().numpy())
            all_t_mvc.append(batch["muscle_mvc"][ergo_m].float().cpu().numpy())
            all_ergo_m.append(batch["has_com_label"][ergo_m].float().cpu().numpy())

        pres_v = batch.get("presence_valid", torch.ones(bsz, device=device)).float()
        all_pres_p.append(out["hand_meta"][:, 0].float().cpu().numpy())
        all_pres_t.append(batch["hand_presence"].float().cpu().numpy())
        all_pres_v.append(pres_v.cpu().numpy())

    pres_p = np.concatenate(all_pres_p, axis=0)
    pres_t = np.concatenate(all_pres_t, axis=0)
    pres_v = np.concatenate(all_pres_v, axis=0) > 0.5
    pres_acc = float(np.mean((pres_p[pres_v] >= 0.5) == (pres_t[pres_v] >= 0.5))) if np.any(pres_v) else 0.0

    metrics: Dict[str, float] = {
        "val_loss": total_loss_w / max(total_samples, 1),
        "joints_2d_mae": j2d_err_sum / max(j2d_vis_sum, 1.0),
        "presence_acc": pres_acc,
        "ergo_eval_coverage": round(ergo_total / max(pos_total, 1), 4),
    }
    if all_p_sc:
        p_sc = np.concatenate(all_p_sc, axis=0)
        t_sc = np.concatenate(all_t_sc, axis=0)
        p_mv = np.concatenate(all_p_mvc, axis=0)
        t_mv = np.concatenate(all_t_mvc, axis=0)
        has_c = np.concatenate(all_ergo_m, axis=0)
        diff = p_sc - t_sc
        metrics["overall_mae"] = float(np.mean(np.abs(diff[:, 0])))
        metrics["mvc_mae_pct"] = float(np.mean(np.abs(p_mv - t_mv)))
        if np.std(p_sc[:, 0]) > 1e-6 and np.std(t_sc[:, 0]) > 1e-6:
            metrics["overall_pearson_r"] = float(pearsonr(p_sc[:, 0], t_sc[:, 0]).statistic)
            metrics["overall_spearman_rho"] = float(spearmanr(p_sc[:, 0], t_sc[:, 0]).statistic)
        else:
            metrics["overall_pearson_r"] = 0.0
            metrics["overall_spearman_rho"] = 0.0
        if np.any(has_c > 0.5):
            metrics["mae_com_balance"] = float(np.mean(np.abs(diff[has_c > 0.5, 5])))
        else:
            metrics["mae_com_balance"] = 0.0
    else:
        metrics["overall_mae"] = 0.0
        metrics["mvc_mae_pct"] = 0.0
        metrics["overall_pearson_r"] = 0.0
        metrics["overall_spearman_rho"] = 0.0
        metrics["mae_com_balance"] = 0.0
    return metrics


def train_stage2_biomech(
    train_ds: Dataset,
    val_ds: Dataset,
    output_dir: Path,
    epochs: int = 22,
    batch_size: int = 192,
    lr: float = 4.5e-4,
    num_workers: int = 8,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    eff_workers = min(6, num_workers, max(1, (os.cpu_count() or 4) - 1)) if num_workers > 0 else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"), drop_last=True,
        persistent_workers=(eff_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(eff_workers > 0),
    )

    model = GraspErgonomicsNet(backbone_name=DEFAULT_BACKBONE, pretrained=True).to(device)
    criterion = GraspErgonomicsLoss().to(device)

    tot_p, _ = model.count_parameters()
    log_hb(f"[Stage-2 Biomech SimCC] Params={tot_p/1e6:.2f}M | Train={len(train_ds)} | Val={len(val_ds)} | dtype={amp_dtype}")

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    hd_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr * 0.30}, {"params": hd_params, "lr": lr}],
        weight_decay=2.0e-2,
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup = max(1, int(0.07 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    best_composite = float("inf")
    best_path = output_dir / "biomech_best.pt"
    last_path = output_dir / "biomech_last.pt"
    history: List[Dict[str, float]] = []
    hist_path = output_dir / "history_v1.json"

    start_epoch = 1
    if last_path.exists():
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
            saved_ep = int(ck.get("epoch", 0))
            if 0 < saved_ep <= epochs:
                model.load_state_dict(ck["model_state_dict"])
                if "optimizer_state_dict" in ck:
                    optimizer.load_state_dict(ck["optimizer_state_dict"])
                if "scheduler_state_dict" in ck:
                    scheduler.load_state_dict(ck["scheduler_state_dict"])
                best_composite = float(ck.get("best_composite", best_composite))
                if hist_path.exists():
                    history = json.loads(hist_path.read_text(encoding="utf-8"))[:saved_ep]
                start_epoch = saved_ep + 1
                log_hb(f"[Stage-2 Biomech] Resuming from epoch {saved_ep} (best_comp={best_composite:.4f})")
        except Exception as exc:
            log_hb(f"[Stage-2 Biomech] Fresh start (resume skipped: {exc})")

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
                preds = model(batch["image"])
                losses = criterion(preds, batch)
                loss = losses["total"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                prev_sc = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_sc:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

            run_loss += float(loss.item())
            n_b += 1
            now = time.time()
            if now - t_hb >= 18.0:
                log_hb(
                    f"[Biomech Ep {epoch:02d}/{epochs}] step {step_idx}/{len(train_loader)} | "
                    f"loss={run_loss/n_b:.4f} (2d={float(losses['joints_2d']):.4f}, mvc={float(losses['mvc']):.4f})"
                )
                t_hb = now

        val_m = evaluate_biomech(model, val_loader, criterion, device, amp_dtype)
        elapsed = time.time() - t0
        rec = {"epoch": epoch, "train_loss": round(run_loss / max(n_b, 1), 5), "elapsed_sec": round(elapsed, 1), **val_m}
        history.append(rec)

        # Jointly optimize 2D SimCC pixel precision AND 0-10 musculoskeletal comfort MAE
        comp_err = val_m["overall_mae"] + 18.0 * val_m["joints_2d_mae"] + 2.0 * (1.0 - val_m["presence_acc"])
        log_hb(
            f"[Biomech Ep {epoch:02d}/{epochs} DONE] train_loss={rec['train_loss']:.4f} | "
            f"Overall_MAE={val_m['overall_mae']:.3f} | CoM_MAE={val_m['mae_com_balance']:.3f} | "
            f"MVC_MAE={val_m['mvc_mae_pct']:.2f}% | 2D_MAE={val_m['joints_2d_mae']:.4f} | "
            f"PresAcc={val_m['presence_acc']:.3f} | Spearman={val_m['overall_spearman_rho']:.3f} ({elapsed:.1f}s)"
        )

        payload = {
            "epoch": epoch,
            "model_version": "v1.0",
            "backbone_name": DEFAULT_BACKBONE,
            "head_dim": model.head_dim,
            "num_scores": model.num_scores,
            "img_size": POSE_IMG_SIZE,
            "spatial_size": model.spatial_size,
            "simcc_bins": model.simcc_bins,
            "val_metrics": val_m,
            "model_state_dict": model.state_dict(),
        }
        if comp_err < best_composite:
            best_composite = comp_err
            torch.save(payload, best_path)
            log_hb(f"  -> Saved new best biomech checkpoint (comp={comp_err:.4f}) to {best_path}")

        resume_payload = {
            **payload,
            "best_composite": best_composite,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(resume_payload, last_path)

        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    export_to_onnx(best_path, output_dir / "yoho_biomech.onnx")
    return best_path


def run_local_smoke_test(freihand_root: Path) -> None:
    """30-second end-to-end smoke test of both training loops & ONNX exports on tiny subsets."""
    import tempfile

    log_hb("Running local end-to-end smoke test of Stage-1 Detector + Stage-2 SimCC Biomech...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fake_index = {"pos_hand_imgs": [], "pos_device_only_imgs": [], "clean_neg_imgs": []}
        det_tr = YOHOMultiSourceDetectorDataset(
            fake_index, td_p, freihand_root=freihand_root, is_train=True, max_neg_imgs=0, macro_freihand_samples=24
        )
        det_va = YOHOMultiSourceDetectorDataset(
            fake_index, td_p, freihand_root=freihand_root, is_train=False, max_neg_imgs=0, macro_freihand_samples=12
        )
        train_stage1_detector(det_tr, det_va, td_p / "out", epochs=1, batch_size=8, num_workers=0)

        bio_tr = FreiHANDErgonomicsDataset(freihand_root, split="train", bg_versions=(0,), max_samples=24)
        bio_va = FreiHANDErgonomicsDataset(freihand_root, split="val", bg_versions=(0,), max_samples=12)
        train_stage2_biomech(bio_tr, bio_va, td_p / "out", epochs=1, batch_size=8, num_workers=0)
    log_hb("[SMOKE TEST PASSED] Both pure-ONNX training & export pipelines verified end-to-end!")


def main() -> None:
    p = argparse.ArgumentParser(description="YOHO v1.0 H100/A100 Full Distillation & Pure-ONNX Training")
    p.add_argument("--data-root", type=str, default="/content/data")
    p.add_argument("--output-dir", type=str, default="/content/yoho_v1_out")
    p.add_argument("--det-epochs", type=int, default=16)
    p.add_argument("--det-batch-size", type=int, default=128)
    p.add_argument("--biomech-epochs", type=int, default=22)
    p.add_argument("--biomech-batch-size", type=int, default=192)
    p.add_argument("--max-wild-crops", type=int, default=65000)
    p.add_argument("--freihand-bg-versions", type=int, default=3)
    p.add_argument("--smoke-test-freihand", type=str, default=None)
    p.add_argument("--stage", choices=["all", "prep", "det", "biomech"], default="all")
    args = p.parse_args()

    set_seed(42)
    if args.smoke_test_freihand:
        run_local_smoke_test(Path(args.smoke_test_freihand))
        return

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = prepare_all_datasets_on_vm(data_root)
    tr_index = build_coco_unified_index(
        paths["inst_train"], paths["wb_train"], paths["coco"] / "train2017", data_root / "coco_wb_train_index.json"
    )
    va_index = build_coco_unified_index(
        paths["inst_val"], paths["wb_val"], paths["coco"] / "val2017", data_root / "coco_wb_val_index.json"
    )

    wild_tr_dir = data_root / "wild_crops_train"
    wild_va_dir = data_root / "wild_crops_val"
    distill_wild_coco_crops_offline(tr_index, paths["coco"] / "train2017", wild_tr_dir, max_crops=args.max_wild_crops, is_val=False)
    distill_wild_coco_crops_offline(va_index, paths["coco"] / "val2017", wild_va_dir, max_crops=3200, is_val=True)

    # Pre-cache FreiHAND 32,560 MyoHand 39-muscle labels once
    build_or_load_ergonomics_cache(paths["freihand"])
    if args.stage == "prep":
        log_hb("Data preparation and offline distillation complete!")
        return

    if args.stage in ("all", "det"):
        det_tr_ds = YOHOMultiSourceDetectorDataset(
            tr_index, paths["coco"] / "train2017", freihand_root=paths["freihand"],
            is_train=True, max_neg_imgs=32000, macro_freihand_samples=22000,
        )
        det_va_ds = YOHOMultiSourceDetectorDataset(
            va_index, paths["coco"] / "val2017", freihand_root=paths["freihand"],
            is_train=False, max_neg_imgs=1500, macro_freihand_samples=1200,
        )
        train_stage1_detector(
            det_tr_ds, det_va_ds, output_dir, epochs=args.det_epochs, batch_size=args.det_batch_size
        )

    if args.stage in ("all", "biomech"):
        bg_v = tuple(range(max(1, min(4, args.freihand_bg_versions))))
        fh_tr = FreiHANDErgonomicsDataset(paths["freihand"], split="train", bg_versions=bg_v, neg_prob=0.06)
        fh_va = FreiHANDErgonomicsDataset(paths["freihand"], split="val", bg_versions=(0,), eval_neg_prob=0.08)
        wild_tr = WildDistilledCropDataset(wild_tr_dir, is_train=True)
        wild_va = WildDistilledCropDataset(wild_va_dir, is_train=False)

        bio_tr_ds = ConcatDataset([fh_tr, wild_tr])
        bio_va_ds = ConcatDataset([fh_va, wild_va])
        train_stage2_biomech(
            bio_tr_ds, bio_va_ds, output_dir, epochs=args.biomech_epochs, batch_size=args.biomech_batch_size
        )

        # Unseen FreiHAND Test Split Evaluation
        fh_test = FreiHANDErgonomicsDataset(paths["freihand"], split="test", bg_versions=(0,), eval_neg_prob=0.08)
        test_loader = DataLoader(fh_test, batch_size=args.biomech_batch_size, shuffle=False, num_workers=4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        best_ckpt = torch.load(output_dir / "biomech_best.pt", map_location=device, weights_only=False)
        best_m = GraspErgonomicsNet(backbone_name=DEFAULT_BACKBONE, pretrained=False).to(device)
        best_m.load_state_dict(best_ckpt["model_state_dict"])
        amp_dtype = _select_amp_dtype(device)
        fh_test_m = evaluate_biomech(best_m, test_loader, GraspErgonomicsLoss().to(device), device, amp_dtype)
        wild_va_loader = DataLoader(wild_va, batch_size=args.biomech_batch_size, shuffle=False, num_workers=4)
        wild_val_m = evaluate_biomech(best_m, wild_va_loader, GraspErgonomicsLoss().to(device), device, amp_dtype)

        summary_metrics = {
            "freihand_unseen_test": fh_test_m,
            "coco_wholebody_wild_val": wild_val_m,
            "det_val": torch.load(output_dir / "det_best.pt", map_location="cpu", weights_only=False).get("val_metrics", {})
            if (output_dir / "det_best.pt").exists() else {},
        }
        (output_dir / "metrics_v1.json").write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")
        log_hb(f"[ALL DONE] Summary metrics:\n{json.dumps(summary_metrics, indent=2)}")


if __name__ == "__main__":
    main()
