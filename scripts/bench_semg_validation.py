"""Public Forearm HD-sEMG Validation Benchmark for YOHO MyoHand Solver.

Evaluates YOHO's zero-shot 23-DoF x 39-Muscle static-equilibrium musculoskeletal
solver (`src/biomechanics.py`, Exact BPP active-set QP) against public human forearm
256-channel HD-sEMG synchronized with 5-finger isometric flexion/extension forces
from the open-access PhysioNet Hyser dataset (v2.0.0, ODC-By v1.0, Jiang et al.,
IEEE TNSRE 2021, DOI: 10.13026/hxan-pe94).

Leakage-Free & Fixture-Faithful Protocol (zero parameters fitted to sEMG):
  1. Subject-specific force AND HD-sEMG calibration strictly from independent
     `mvc_dataset` trials (`mvc_force_finger{1..5}_{flexion,extension}` for force;
     `mvc_preprocess_finger{2,3}_{flexion,extension}` for resting noise floor and
     physiological 100% MVC volar/dorsal sEMG denominators). Zero test-sequence
     quantiles or future statistics are used for normalization or active-frame gating.
  2. Fixture-faithful equilibrium constraints: Hyser's rigid 1-axis finger-force rig
     mechanically restrains the wrist (DoFs 0-2) and lateral finger abduction/adduction
     (DoFs 4, 8, 12, 16, 20), so equilibrium is enforced strictly on the 15 measured
     flexion/extension DoFs (`FLEX_EXT_DOF_IDX`), preventing artifactual wrist-balance
     extensor co-activation during pure flexion.
  3. Reports cohort Median, Mean +/- SD, exact paired win counts vs. naive force sum,
     both fixed physiological 100 ms EMD (Cavanagh & Komi, 1979) and raw 0 ms unshifted
     metrics, and strict bidirectional (row + column) compartment selectivity counts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.biomechanics import (
    MYOHAND_FMAX_N,
    MYOHAND_R_FUNC_M,
    _solve_bounded_muscle_qp,
)

HYSER_S3_BASE = "https://physionet-open.s3.amazonaws.com/hd-semg/2.0.0"

# Extrinsic digit muscle compartments directly observed by forearm surface HD-sEMG grids:
DIGIT_FLEXOR_IDX = (8, 9, 10, 11, 12, 13, 14, 15, 24)      # FDS5..2, FDP5..2, FPL
DIGIT_EXTENSOR_IDX = (16, 17, 18, 19, 20, 21, 22, 23, 25)  # EDC5..2, EDM, EIP, EPL, EPB, APL

# 15 measured flexion/extension DoFs on Hyser's rigid 1-axis isometric finger-cuff rig
# (wrist DoFs 0-2 and lateral finger abduction DoFs 4, 8, 12, 16, 20 are mechanically supported by rig)
FLEX_EXT_DOF_IDX = (3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22)

# Published 50th-percentile adult single-finger isometric MVC fingertip forces [N]
# (Kong & Lowe, 2005; Li et al., 1998: Thumb, Index, Middle, Ring, Little; Ext ~ 0.55x Flex)
ANTHRO_MVC_FLEX_N: np.ndarray = np.array([48.0, 38.0, 40.0, 30.0, 22.0], dtype=np.float64)
ANTHRO_MVC_EXT_N: np.ndarray = ANTHRO_MVC_FLEX_N * 0.55

# 50th-percentile fingertip-to-joint perpendicular moment arms [m] matching MYOHAND_R_FUNC_M signs:
DIGIT_JOINT_LEVERS: Tuple[Tuple[Tuple[int, float], ...], ...] = (
    ((3, -0.058), (5, -0.036), (6, -0.016)),   # Thumb: cmc_flexion, mp_flexion, ip_flexion
    ((7, +0.068), (9, +0.038), (10, +0.015)),  # Index: mcp2, pm2, md2
    ((11, +0.074), (13, +0.042), (14, +0.016)), # Middle: mcp3, pm3, md3
    ((15, +0.068), (17, +0.038), (18, +0.015)), # Ring: mcp4, pm4, md4
    ((19, +0.056), (21, +0.031), (22, +0.013)), # Little: mcp5, pm5, md5
)

G_NEUTRAL: np.ndarray = MYOHAND_R_FUNC_M * MYOHAND_FMAX_N[None, :]
G_RIG_FLEX_EXT: np.ndarray = G_NEUTRAL[list(FLEX_EXT_DOF_IDX), :]

# Independent MVC EMG calibration fingers (Index + Middle span primary volar FDS/FDP & dorsal EDC grids)
MVC_EMG_FINGERS: Tuple[int, ...] = (2, 3)


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - float(np.mean(x))
    ym = y - float(np.mean(y))
    denom = math.sqrt(float(np.sum(xm * xm)) * float(np.sum(ym * ym)))
    return float(np.sum(xm * ym) / denom) if denom > 1e-12 else 0.0


def _rankdata_avg(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    n = v.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    return _pearson_r(_rankdata_avg(x), _rankdata_avg(y))


def _download_small(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _download_range_parallel(
    url: str,
    dest: Path,
    expected_bytes: int,
    workers: int = 24,
    chunk_bytes: int = 262144,
    retries: int = 8,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        return

    n_chunks = (expected_bytes + chunk_bytes - 1) // chunk_bytes
    ranges = [
        (i, i * chunk_bytes, min((i + 1) * chunk_bytes, expected_bytes) - 1)
        for i in range(n_chunks)
    ]

    def fetch_one(item: Tuple[int, int, int]) -> Tuple[int, bytes]:
        idx, start, end = item
        want = end - start + 1
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    buf = resp.read()
                if len(buf) == want:
                    return idx, buf
                last_err = RuntimeError(f"Short chunk {idx}: got {len(buf)} != {want}")
            except Exception as exc:
                last_err = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Chunk {idx} failed for {url}: {last_err}")

    buf = bytearray(expected_bytes)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, chunk in ex.map(fetch_one, ranges):
            start = idx * chunk_bytes
            buf[start : start + len(chunk)] = chunk

    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(buf)
    tmp.replace(dest)
    dt = max(time.time() - t0, 1e-3)
    print(f"  [DL] {dest.name} ({expected_bytes / 1e6:.2f} MB in {dt:.1f}s, {expected_bytes / 1024.0 / dt:.0f} KB/s)")


def parse_wfdb_header(hea_path: Path) -> Dict[str, object]:
    lines = [
        ln.strip()
        for ln in hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    hdr = lines[0].split()
    n_sig = int(hdr[1])
    fs = float(hdr[2])
    n_samp = int(hdr[3])

    gains = np.zeros(n_sig, dtype=np.float64)
    baselines = np.zeros(n_sig, dtype=np.float64)
    first_vals = np.zeros(n_sig, dtype=np.int64)
    names: List[str] = []

    for i, ln in enumerate(lines[1 : 1 + n_sig]):
        parts = ln.split()
        g_token = parts[2]
        if "(" in g_token:
            g_part, rest = g_token.split("(", 1)
            b_part = rest.split(")", 1)[0]
            gains[i] = float(g_part)
            baselines[i] = float(b_part)
        else:
            gains[i] = float(g_token.split("/", 1)[0])
            baselines[i] = 0.0
        first_vals[i] = int(parts[5])
        names.append(parts[-1])

    return {
        "n_sig": n_sig,
        "fs": fs,
        "n_samp": n_samp,
        "gains": gains,
        "baselines": baselines,
        "first_vals": first_vals,
        "names": names,
    }


def load_wfdb_record(cache_dir: Path, rel_no_ext: str, workers: int = 32) -> Tuple[np.ndarray, Dict[str, object]]:
    hea_path = cache_dir / f"{rel_no_ext}.hea"
    dat_path = cache_dir / f"{rel_no_ext}.dat"
    _download_small(f"{HYSER_S3_BASE}/{rel_no_ext}.hea", hea_path)
    meta = parse_wfdb_header(hea_path)
    n_sig = int(meta["n_sig"])
    n_samp = int(meta["n_samp"])
    expected_bytes = n_samp * n_sig * 2
    if expected_bytes > 500_000:
        _download_range_parallel(f"{HYSER_S3_BASE}/{rel_no_ext}.dat", dat_path, expected_bytes, workers=workers)
    else:
        _download_small(f"{HYSER_S3_BASE}/{rel_no_ext}.dat", dat_path)

    raw = np.fromfile(dat_path, dtype="<i2")
    if raw.size != n_samp * n_sig:
        raise RuntimeError(f"Corrupt WFDB record {dat_path}: got {raw.size} samples, expected {n_samp * n_sig}")
    arr = raw.reshape(n_samp, n_sig)
    first_vals = np.asarray(meta["first_vals"], dtype=np.int64)
    if not np.all(arr[0].astype(np.int64) == first_vals):
        raise RuntimeError(f"WFDB first-sample checksum mismatch in {dat_path}")

    phys = (arr.astype(np.float64) - np.asarray(meta["baselines"])[None, :]) / np.asarray(meta["gains"])[None, :]
    return phys, meta


def build_finger_force_torques(force_newtons_5: np.ndarray) -> np.ndarray:
    """Convert signed 5-finger fingertip forces [N] (+ = flexion, - = extension) to 23-DoF MyoHand torques."""
    tau = np.zeros(23, dtype=np.float64)
    for d in range(5):
        f_n = float(force_newtons_5[d])
        for dof_idx, lever_m in DIGIT_JOINT_LEVERS[d]:
            tau[dof_idx] += f_n * lever_m
    return tau


def select_clean_grid_channels(emg: np.ndarray, ch_names: List[str], prefixes: Tuple[str, ...]) -> List[int]:
    """Identify clean HD-sEMG electrodes from independent MVC calibration recordings (no test-set peeking)."""
    cols = [i for i, nm in enumerate(ch_names) if nm.startswith(prefixes)]
    if len(cols) < 32:
        raise RuntimeError(f"Unexpected Hyser channel layout for {prefixes}: {len(cols)} channels")
    ch_rms = np.sqrt(np.mean(emg[:, cols] ** 2, axis=0))
    med = float(np.median(ch_rms))
    if med <= 1e-12:
        return cols
    keep = [c for c, r in zip(cols, ch_rms) if 0.20 * med <= r <= 2.20 * med]
    return keep if len(keep) >= 32 else cols


def compute_grid_rms_envelope(
    emg: np.ndarray,
    keep_cols: List[int],
    fs_emg: float,
    t_eval_s: np.ndarray,
    win_ms: float = 250.0,
) -> np.ndarray:
    """Compute exact centered 250 ms per-channel RMS averaged over pre-selected clean electrodes."""
    n_samp = emg.shape[0]
    half = max(1, int(round(0.5 * (win_ms / 1000.0) * fs_emg)))
    centers = np.clip(np.round(t_eval_s * fs_emg).astype(np.int64), 0, n_samp - 1)
    starts = np.maximum(0, centers - half)
    ends = np.minimum(n_samp, centers + half + 1)
    counts = np.maximum(ends - starts, 1)[:, None].astype(np.float64)

    sub = emg[:, keep_cols]
    cs = np.vstack([np.zeros((1, sub.shape[1]), dtype=np.float64), np.cumsum(sub * sub, axis=0)])
    per_ch_rms = np.sqrt(np.maximum((cs[ends] - cs[starts]) / counts, 0.0))
    return np.mean(per_ch_rms, axis=1)


def calibrate_subject_mvc_emg(
    cache_dir: Path,
    sub_tag: str,
    workers: int = 32,
) -> Dict[str, object]:
    """Calibrate resting floor, clean electrode masks & 100% MVC RMS strictly from independent mvc_dataset."""
    flex_peaks: List[float] = []
    ext_peaks: List[float] = []
    flex_floors: List[float] = []
    ext_floors: List[float] = []
    flex_cols: Optional[List[int]] = None
    ext_cols: Optional[List[int]] = None

    for f_id in MVC_EMG_FINGERS:
        emg_f, meta_f = load_wfdb_record(
            cache_dir, f"mvc_dataset/{sub_tag}/mvc_preprocess_finger{f_id}_flexion", workers=workers
        )
        fs_e = float(meta_f["fs"])
        names_e = list(meta_f["names"])
        if flex_cols is None:
            flex_cols = select_clean_grid_channels(emg_f, names_e, ("FD-", "FP-"))
        t_mvc = np.arange(0.15, emg_f.shape[0] / fs_e - 0.15, 0.05)
        env_f = compute_grid_rms_envelope(emg_f, flex_cols, fs_e, t_mvc, win_ms=250.0)
        # First 0.5 s of MVC trial is pre-contraction rest cue
        flex_floors.append(float(np.median(env_f[: max(3, int(0.5 / 0.05))])))
        flex_peaks.append(float(np.percentile(env_f, 98.0)))

        emg_e, meta_e = load_wfdb_record(
            cache_dir, f"mvc_dataset/{sub_tag}/mvc_preprocess_finger{f_id}_extension", workers=workers
        )
        fs_ee = float(meta_e["fs"])
        if ext_cols is None:
            ext_cols = select_clean_grid_channels(emg_e, list(meta_e["names"]), ("ED-", "EP-"))
        t_mvce = np.arange(0.15, emg_e.shape[0] / fs_ee - 0.15, 0.05)
        env_e = compute_grid_rms_envelope(emg_e, ext_cols, fs_ee, t_mvce, win_ms=250.0)
        ext_floors.append(float(np.median(env_e[: max(3, int(0.5 / 0.05))])))
        ext_peaks.append(float(np.percentile(env_e, 98.0)))

    floor_flex = float(np.min(flex_floors))
    floor_ext = float(np.min(ext_floors))
    span_flex = max(float(np.max(flex_peaks)) - floor_flex, 1e-6)
    span_ext = max(float(np.max(ext_peaks)) - floor_ext, 1e-6)
    return {
        "flex_cols": flex_cols or [],
        "ext_cols": ext_cols or [],
        "floor_flex": floor_flex,
        "floor_ext": floor_ext,
        "span_flex": span_flex,
        "span_ext": span_ext,
    }


def evaluate_subject_trial(
    cache_dir: Path,
    subject_id: int,
    sample_id: int,
    emd_ms: float = 100.0,
    workers: int = 32,
    eval_hz: float = 20.0,
) -> Dict[str, object]:
    sub_tag = f"subject{subject_id:02d}_session1"
    print(f"\n[Subject {subject_id:02d} | random_sample{sample_id}] Calibrating independent MVC force + MVC HD-sEMG...")

    # 1. Subject-specific MVC force calibration (strictly from mvc_dataset)
    mvc_flex_v = np.zeros(5, dtype=np.float64)
    mvc_ext_v = np.zeros(5, dtype=np.float64)
    for d in range(5):
        f_flex, _ = load_wfdb_record(cache_dir, f"mvc_dataset/{sub_tag}/mvc_force_finger{d+1}_flexion", workers=workers)
        ch_f = f_flex[:, d] - float(np.median(f_flex[:50, d]))
        mvc_flex_v[d] = max(float(np.percentile(-ch_f, 99.5)), 0.05)

        f_ext, _ = load_wfdb_record(cache_dir, f"mvc_dataset/{sub_tag}/mvc_force_finger{d+1}_extension", workers=workers)
        ch_e = f_ext[:, d] - float(np.median(f_ext[:50, d]))
        mvc_ext_v[d] = max(float(np.percentile(ch_e, 99.5)), 0.05)

    # 2. Independent MVC HD-sEMG calibration (strictly from mvc_dataset — ZERO test-sequence quantiles!)
    emg_cal = calibrate_subject_mvc_emg(cache_dir, sub_tag, workers=workers)

    # 3. Load held-out continuous 5-finger random force (100 Hz) + 256-ch HD-sEMG (2048 Hz)
    force_raw, meta_f = load_wfdb_record(
        cache_dir, f"random_dataset/{sub_tag}/random_force_sample{sample_id}", workers=workers
    )
    emg_raw, meta_e = load_wfdb_record(
        cache_dir, f"random_dataset/{sub_tag}/random_preprocess_sample{sample_id}", workers=workers
    )

    fs_f = float(meta_f["fs"])
    fs_e = float(meta_e["fs"])
    dur_s = min(force_raw.shape[0] / fs_f, emg_raw.shape[0] / fs_e)

    # Baseline-subtract force channels using initial 0.5 s pre-contraction cue
    force_zero = force_raw - np.median(force_raw[: int(0.5 * fs_f)], axis=0, keepdims=True)
    # Hyser convention (verified from mvc_force): negative voltage = flexion, positive voltage = extension
    v_pos = -force_zero
    force_n_all = np.where(
        v_pos >= 0.0,
        np.clip(v_pos / mvc_flex_v[None, :], 0.0, 1.25) * ANTHRO_MVC_FLEX_N[None, :],
        np.clip(v_pos / mvc_ext_v[None, :], -1.25, 0.0) * ANTHRO_MVC_EXT_N[None, :],
    )

    t_eval = np.arange(0.40, dur_s - 0.30, 1.0 / eval_hz)
    f_idx = np.clip(np.round(t_eval * fs_f).astype(np.int64), 0, force_raw.shape[0] - 1)
    force_eval_n = force_n_all[f_idx]

    # 4. Extract physiological %MVC HD-sEMG envelopes using ONLY independent MVC calibration parameters
    flex_cols = list(emg_cal["flex_cols"])
    ext_cols = list(emg_cal["ext_cols"])
    emg_flex_raw = compute_grid_rms_envelope(emg_raw, flex_cols, fs_e, t_eval - emd_ms / 1000.0, win_ms=250.0)
    emg_ext_raw = compute_grid_rms_envelope(emg_raw, ext_cols, fs_e, t_eval - emd_ms / 1000.0, win_ms=250.0)
    emg_flex_0 = compute_grid_rms_envelope(emg_raw, flex_cols, fs_e, t_eval, win_ms=250.0)
    emg_ext_0 = compute_grid_rms_envelope(emg_raw, ext_cols, fs_e, t_eval, win_ms=250.0)

    floor_f = float(emg_cal["floor_flex"])
    span_f = float(emg_cal["span_flex"])
    floor_e = float(emg_cal["floor_ext"])
    span_e = float(emg_cal["span_ext"])

    emg_flex_mvc = np.maximum(emg_flex_raw - floor_f, 0.0) / span_f
    emg_ext_mvc = np.maximum(emg_ext_raw - floor_e, 0.0) / span_e
    emg_total_mvc = np.sqrt(0.5 * (emg_flex_mvc ** 2 + emg_ext_mvc ** 2))

    emg_flex_0_mvc = np.maximum(emg_flex_0 - floor_f, 0.0) / span_f
    emg_ext_0_mvc = np.maximum(emg_ext_0 - floor_e, 0.0) / span_e
    emg_total_0_mvc = np.sqrt(0.5 * (emg_flex_0_mvc ** 2 + emg_ext_0_mvc ** 2))

    # 5. Run YOHO Exact BPP MyoHand QP on the 15 measured flexion/extension DoFs (100% zero-shot)
    n_frames = t_eval.size
    pred_flex_dig = np.zeros(n_frames, dtype=np.float64)
    pred_ext_dig = np.zeros(n_frames, dtype=np.float64)
    pred_total_dig = np.zeros(n_frames, dtype=np.float64)

    flex_dof_idx = list(FLEX_EXT_DOF_IDX)
    for k in range(n_frames):
        tau = build_finger_force_torques(force_eval_n[k])
        a = _solve_bounded_muscle_qp(G_RIG_FLEX_EXT, tau[flex_dof_idx])
        pred_flex_dig[k] = float(np.sqrt(np.mean(a[list(DIGIT_FLEXOR_IDX)] ** 2)))
        pred_ext_dig[k] = float(np.sqrt(np.mean(a[list(DIGIT_EXTENSOR_IDX)] ** 2)))
        pred_total_dig[k] = float(np.sqrt(np.mean(a[list(DIGIT_FLEXOR_IDX + DIGIT_EXTENSOR_IDX)] ** 2)))

    # Baseline comparison: naive sum of measured finger forces (no musculoskeletal solver)
    raw_sum_flex = np.sum(np.maximum(force_eval_n, 0.0), axis=1)
    raw_sum_ext = np.sum(np.maximum(-force_eval_n, 0.0), axis=1)

    # 6. Metrics (Spearman rho, Pearson r, cross-compartment specificity, causal active balance)
    rho_flex = _spearman_rho(pred_flex_dig, emg_flex_mvc)
    r_flex = _pearson_r(pred_flex_dig, emg_flex_mvc)
    rho_ext = _spearman_rho(pred_ext_dig, emg_ext_mvc)
    r_ext = _pearson_r(pred_ext_dig, emg_ext_mvc)
    rho_total = _spearman_rho(pred_total_dig, emg_total_mvc)
    r_total = _pearson_r(pred_total_dig, emg_total_mvc)

    rho_flex_0ms = _spearman_rho(pred_flex_dig, emg_flex_0_mvc)
    rho_ext_0ms = _spearman_rho(pred_ext_dig, emg_ext_0_mvc)
    rho_total_0ms = _spearman_rho(pred_total_dig, emg_total_0_mvc)

    rho_flex_vs_ext = _spearman_rho(pred_flex_dig, emg_ext_mvc)
    rho_ext_vs_flex = _spearman_rho(pred_ext_dig, emg_flex_mvc)

    rho_naive_flex = _spearman_rho(raw_sum_flex, emg_flex_mvc)
    rho_naive_ext = _spearman_rho(raw_sum_ext, emg_ext_mvc)

    # Fixed causal physical threshold (>= 5.0 N L2 finger force; zero test-sequence quantile leakage)
    f_mag = np.linalg.norm(force_eval_n, axis=1)
    active = f_mag >= 5.0
    eps = 1e-6
    pred_bal = (pred_flex_dig - pred_ext_dig) / (pred_flex_dig + pred_ext_dig + eps)
    emg_bal = (emg_flex_mvc - emg_ext_mvc) / (emg_flex_mvc + emg_ext_mvc + eps)
    rho_balance = _spearman_rho(pred_bal[active], emg_bal[active]) if int(np.sum(active)) >= 20 else 0.0

    res = {
        "subject": f"subject{subject_id:02d}",
        "session": "session1",
        "trial": f"random_sample{sample_id}",
        "n_frames": int(n_frames),
        "n_active_frames_ge_5n": int(np.sum(active)),
        "spearman_digit_flexor": round(rho_flex, 4),
        "pearson_digit_flexor": round(r_flex, 4),
        "spearman_digit_extensor": round(rho_ext, 4),
        "pearson_digit_extensor": round(r_ext, 4),
        "spearman_total_forearm": round(rho_total, 4),
        "pearson_total_forearm": round(r_total, 4),
        "spearman_flex_ext_balance": round(rho_balance, 4),
        "cross_rho_flex_pred_vs_ext_emg": round(rho_flex_vs_ext, 4),
        "cross_rho_ext_pred_vs_flex_emg": round(rho_ext_vs_flex, 4),
        "spearman_flexor_0ms_unshifted": round(rho_flex_0ms, 4),
        "spearman_extensor_0ms_unshifted": round(rho_ext_0ms, 4),
        "spearman_total_0ms_unshifted": round(rho_total_0ms, 4),
        "naive_sum_flexor_rho": round(rho_naive_flex, 4),
        "naive_sum_extensor_rho": round(rho_naive_ext, 4),
        "beats_naive_flexor": bool(rho_flex > rho_naive_flex),
        "beats_naive_extensor": bool(rho_ext > rho_naive_ext),
        "bidirectional_selective": bool(
            (rho_flex > rho_flex_vs_ext)
            and (rho_flex > rho_ext_vs_flex)
            and (rho_ext > rho_ext_vs_flex)
            and (rho_ext > rho_flex_vs_ext)
        ),
        "_trace": {
            "t_eval": t_eval,
            "pred_flex": pred_flex_dig,
            "pred_ext": pred_ext_dig,
            "pred_total": pred_total_dig,
            "emg_flex_mvc": emg_flex_mvc,
            "emg_ext_mvc": emg_ext_mvc,
            "emg_total_mvc": emg_total_mvc,
        },
    }
    print(
        f"  -> Flexor rho={rho_flex:.3f} (r={r_flex:.3f}, 0ms={rho_flex_0ms:.3f}, naive={rho_naive_flex:.3f}) | "
        f"Extensor rho={rho_ext:.3f} (r={r_ext:.3f}, 0ms={rho_ext_0ms:.3f}, naive={rho_naive_ext:.3f}) | "
        f"Total rho={rho_total:.3f} | Balance rho={rho_balance:.3f} | "
        f"Cross(F->E={rho_flex_vs_ext:.3f}, E->F={rho_ext_vs_flex:.3f}) | BidirSel={res['bidirectional_selective']}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOHO MyoHand solver against PhysioNet Hyser HD-sEMG.")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    parser.add_argument("--sample", type=int, default=1)
    parser.add_argument("--emd-ms", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "hyser_cache")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-plot", type=Path, default=None)
    args = parser.parse_args()

    results = []
    traces = {}
    for sid in args.subjects:
        res = evaluate_subject_trial(
            args.cache_dir, sid, args.sample, emd_ms=args.emd_ms, workers=args.workers
        )
        traces[res["subject"]] = res.pop("_trace")
        results.append(res)

    def agg(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in results if r[key] is not None]
        return {
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    metric_keys = [
        "spearman_digit_flexor",
        "pearson_digit_flexor",
        "spearman_digit_extensor",
        "pearson_digit_extensor",
        "spearman_total_forearm",
        "pearson_total_forearm",
        "spearman_flex_ext_balance",
        "cross_rho_flex_pred_vs_ext_emg",
        "cross_rho_ext_pred_vs_flex_emg",
        "spearman_flexor_0ms_unshifted",
        "spearman_extensor_0ms_unshifted",
        "spearman_total_0ms_unshifted",
        "naive_sum_flexor_rho",
        "naive_sum_extensor_rho",
    ]
    n_sub = len(results)
    paired = {
        "yoho_beats_naive_flexor": f"{sum(int(r['beats_naive_flexor']) for r in results)}/{n_sub}",
        "yoho_beats_naive_extensor": f"{sum(int(r['beats_naive_extensor']) for r in results)}/{n_sub}",
        "bidirectional_compartment_selective": f"{sum(int(r['bidirectional_selective']) for r in results)}/{n_sub}",
        "flexor_exceeds_cross_both_ways": f"{sum(int(r['spearman_digit_flexor'] > max(r['cross_rho_flex_pred_vs_ext_emg'], r['cross_rho_ext_pred_vs_flex_emg'])) for r in results)}/{n_sub}",
        "extensor_exceeds_cross_both_ways": f"{sum(int(r['spearman_digit_extensor'] > max(r['cross_rho_flex_pred_vs_ext_emg'], r['cross_rho_ext_pred_vs_flex_emg'])) for r in results)}/{n_sub}",
    }

    summary = {
        "dataset": "PhysioNet Hyser HD-sEMG v2.0.0 (DOI: 10.13026/hxan-pe94, License: ODC-By v1.0)",
        "citation": "Jiang et al., Open Access Dataset, Toolbox and Benchmark Processing Results of High-Density Surface Electromyogram Recordings, IEEE TNSRE, 2021",
        "protocol": (
            f"Leakage-free zero-shot MyoHand Exact-BPP QP on 15 flexion/extension DoFs (wrist & lateral abduction mechanically "
            f"constrained by Hyser rig), continuous 5-finger random_sample{args.sample} (25 s @ 20 Hz); EMG normalized strictly "
            f"from independent mvc_dataset (fingers 2 & 3 flexion/extension), fixed causal active gate >= 5.0 N, fixed physiological {args.emd_ms:.0f} ms EMD (+ 0 ms unshifted)"
        ),
        "n_subjects": n_sub,
        "total_frames_evaluated": int(sum(r["n_frames"] for r in results)),
        "emd_ms": float(args.emd_ms),
        "paired_win_and_selectivity": paired,
        "aggregate": {k: agg(k) for k in metric_keys},
        "per_subject": results,
    }

    print("\n=== AGGREGATE LEAKAGE-FREE HYSER HD-sEMG SUMMARY ===")
    for k, v in paired.items():
        print(f"  {k:38s}: {v}")
    for k, v in summary["aggregate"].items():
        print(f"  {k:34s}: median={v['median']:.4f} | mean={v['mean']:.4f} +/- {v['std']:.4f} (range=[{v['min']:.4f}, {v['max']:.4f}])")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON summary to {args.out_json}")

    if args.out_plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        med_rho = summary["aggregate"]["spearman_digit_flexor"]["median"]
        rep = min(results, key=lambda r: abs(float(r["spearman_digit_flexor"]) - med_rho))
        tr = traces[rep["subject"]]

        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=160, gridspec_kw={"width_ratios": [1.3, 1.05]})
        fig.patch.set_facecolor("#ffffff")

        ax = axes[0]
        # Scale predicted activation purely for visual overlay against physiological MVC-normalized EMG
        p_scale = max(float(np.max(tr["emg_flex_mvc"])), 0.1) / max(float(np.max(tr["pred_flex"])), 1e-9)
        ax.plot(tr["t_eval"], tr["emg_flex_mvc"] * 100.0, color="#2563eb", lw=1.6, label="Real 128-ch Volar HD-sEMG (%MVC via mvc_dataset)")
        ax.plot(tr["t_eval"], tr["pred_flex"] * p_scale * 100.0, color="#ea580c", lw=1.5, ls="--", label="YOHO MyoHand Exact-BPP QP Flexors (scaled)")
        ax.set_title(
            f"Continuous 5-Finger Multi-DoF Trial ({rep['subject']}, cohort median)\n"
            f"Flexor Spearman rho = {rep['spearman_digit_flexor']:.3f}, Pearson r = {rep['pearson_digit_flexor']:.3f}",
            fontsize=10.2,
            fontweight="bold",
        )
        ax.set_xlabel("Time (s)", fontsize=9.5)
        ax.set_ylabel("Volar Forearm Activation (%MVC)", fontsize=9.5)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)

        ax2 = axes[1]
        xs = np.arange(len(results))
        w = 0.27
        ax2.bar(xs - w, [r["spearman_digit_flexor"] for r in results], width=w, color="#2563eb", label="Flexors (FD+FP)")
        ax2.bar(xs, [r["spearman_digit_extensor"] for r in results], width=w, color="#ea580c", label="Extensors (ED+EP)")
        ax2.bar(xs + w, [r["spearman_flex_ext_balance"] for r in results], width=w, color="#0f766e", label="Flex-Ext Balance")
        ax2.axhline(summary["aggregate"]["spearman_digit_flexor"]["median"], color="#2563eb", ls=":", lw=1.2)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([f"S{int(r['subject'][-2:]):02d}" for r in results], fontsize=8.5)
        ax2.set_ylim(0.0, 1.18)
        ax2.set_ylabel("Spearman Rank Correlation (rho)", fontsize=9.5)
        ax2.set_title(
            f"Public PhysioNet Hyser Dataset (N={len(results)}, Leakage-Free)\n"
            f"Median Flexor rho = {summary['aggregate']['spearman_digit_flexor']['median']:.3f} | "
            f"Median Extensor rho = {summary['aggregate']['spearman_digit_extensor']['median']:.3f}",
            fontsize=10.0,
            fontweight="bold",
        )
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True, columnspacing=0.9, handlelength=1.4)

        plt.tight_layout()
        args.out_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out_plot, dpi=160, metadata={"Software": None, "Author": None, "Title": None})
        plt.close(fig)
        print(f"Saved clean validation plot to {args.out_plot}")


if __name__ == "__main__":
    main()
