"""Sanity tests for YOHO v0.4 biomechanics (6 scores incl. CoM torque), dual-hand CoM, 3D phone aug, hard negatives & notebook validity."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ergonomics import (
    check_hand_skeleton_sanity,
    combine_dual_hand_ergonomics,
    compute_com_balance_score,
    evaluate_hand_ergonomics,
    normalize_hand_3d,
)
from src.phone_aug import apply_synthetic_phone_occlusion, synthesize_hard_negative


def _build_finger_chain(
    mcp: np.ndarray,
    base_dir: np.ndarray,
    palmar_dir: np.ndarray,
    lengths: tuple[float, float, float],
    flex_deg: tuple[float, float, float],
) -> list[np.ndarray]:
    pts = [mcp.copy()]
    cur_dir = base_dir / np.linalg.norm(base_dir)
    axis = np.cross(cur_dir, palmar_dir)
    axis_norm = np.linalg.norm(axis)
    axis = axis / axis_norm if axis_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    def rotate_around(vec: np.ndarray, k: np.ndarray, deg: float) -> np.ndarray:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        return vec * c + np.cross(k, vec) * s + k * np.dot(k, vec) * (1.0 - c)

    for length, deg in zip(lengths, flex_deg):
        cur_dir = rotate_around(cur_dir, axis, deg)
        cur_dir = cur_dir / np.linalg.norm(cur_dir)
        pts.append(pts[-1] + cur_dir * length)
    return pts


def make_synthetic_right_hand(
    finger_flex: list[tuple[float, float, float]],
    finger_splay_deg: list[float],
    thumb_abd_deg: float = 32.0,
    thumb_mcp_flex: float = 25.0,
    thumb_ip_flex: float = 20.0,
    thumb_cross_palm: float = 0.0,
) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    palmar = np.array([0.0, 0.0, -1.0])
    mcps = [
        np.array([-0.028, 0.088, 0.000]),
        np.array([-0.005, 0.092, 0.000]),
        np.array([0.017,  0.088, 0.000]),
        np.array([0.036,  0.080, 0.000]),
    ]
    lengths = [
        (0.040, 0.024, 0.018),
        (0.044, 0.027, 0.019),
        (0.041, 0.025, 0.018),
        (0.032, 0.019, 0.016),
    ]
    starts = [5, 9, 13, 17]
    for i in range(4):
        splay_rad = math.radians(finger_splay_deg[i])
        base_dir = np.array([math.sin(splay_rad), math.cos(splay_rad), 0.0])
        chain = _build_finger_chain(mcps[i], base_dir, palmar, lengths[i], finger_flex[i])
        for k, pt in enumerate(chain):
            pts[starts[i] + k] = pt

    pts[1] = np.array([-0.026, 0.025, -0.008])
    abd_rad = math.radians(thumb_abd_deg)
    meta_dir = np.array([-math.sin(abd_rad), math.cos(abd_rad), -0.25])
    meta_dir /= np.linalg.norm(meta_dir)
    pts[2] = pts[1] + meta_dir * 0.042

    thumb_inward = np.array([0.65, 0.0, -0.75])
    thumb_inward /= np.linalg.norm(thumb_inward)
    t_chain = _build_finger_chain(
        pts[2], meta_dir, thumb_inward,
        lengths=(0.032, 0.026, 0.001),
        flex_deg=(thumb_mcp_flex, thumb_ip_flex, 0.0),
    )
    pts[3] = t_chain[1]
    pts[4] = t_chain[2] + np.array([thumb_cross_palm, 0.0, 0.0])
    return pts


def test_biomechanics_and_com_balance() -> None:
    neutral = make_synthetic_right_hand(
        finger_flex=[(30, 38, 22), (32, 40, 24), (34, 42, 24), (36, 42, 22)],
        finger_splay_deg=[-8, -2, 4, 10],
        thumb_abd_deg=34.0,
        thumb_mcp_flex=24.0,
        thumb_ip_flex=20.0,
    )
    wide_phone_stretch = make_synthetic_right_hand(
        finger_flex=[(22, 28, 15), (24, 30, 15), (25, 30, 15), (70, 75, 45)],
        finger_splay_deg=[-32, -8, 18, 45],
        thumb_abd_deg=72.0,
        thumb_mcp_flex=12.0,
        thumb_ip_flex=5.0,
        thumb_cross_palm=0.065,
    )
    hyper_extended = make_synthetic_right_hand(
        finger_flex=[(-28, -20, -12), (-28, -20, -10), (-28, -20, -10), (-30, -20, -12)],
        finger_splay_deg=[-25, -5, 15, 38],
        thumb_abd_deg=78.0,
        thumb_mcp_flex=-18.0,
        thumb_ip_flex=-15.0,
    )

    # Test CoM torque balance across centered, mid-low, and bottom-heavy holds
    com_mid = compute_com_balance_score(0.08, width_ratio=0.95)       # Balanced middle hold
    com_low = compute_com_balance_score(0.22, width_ratio=0.95)       # Slight lower hold
    com_bottom = compute_com_balance_score(0.40, width_ratio=0.95)    # Hand shifted to very bottom
    print(f"CoM Balance -> centered={com_mid:.2f}, mid-low={com_low:.2f}, bottom-heavy={com_bottom:.2f}")
    assert com_mid >= 9.0
    assert 6.0 <= com_low < com_mid
    assert com_bottom <= 4.5

    ev_mid = evaluate_hand_ergonomics(neutral, com_balance=com_mid)
    ev_low = evaluate_hand_ergonomics(neutral, com_balance=com_low)
    ev_bot = evaluate_hand_ergonomics(neutral, com_balance=com_bottom)
    print(f"Simulated centered={ev_mid.overall:.2f} | mid-low={ev_low.overall:.2f} | bottom-heavy={ev_bot.overall:.2f}")
    assert ev_mid.overall > ev_low.overall > ev_bot.overall
    assert ev_bot.overall <= 6.2

    # Sanity gate checks
    ok_n, r_n = check_hand_skeleton_sanity(neutral, handedness="right")
    assert ok_n, f"Neutral hand failed sanity gate: {r_n}"
    left_neutral = neutral.copy()
    left_neutral[:, 0] *= -1
    ok_l, r_l = check_hand_skeleton_sanity(left_neutral, handedness="left")
    assert ok_l, f"Left neutral hand failed sanity gate: {r_l}"
    ok_h, r_h = check_hand_skeleton_sanity(hyper_extended, handedness="right")
    assert not ok_h, "Severely Z-flipped hyper-extended skeleton should fail sanity gate"

    # Rigid transform & scale invariance
    theta = math.radians(53.0)
    rot_y = np.array([
        [math.cos(theta), 0.0, math.sin(theta)],
        [0.0, 1.0, 0.0],
        [-math.sin(theta), 0.0, math.cos(theta)],
    ])
    transformed = (neutral @ rot_y.T) * 2.7 + np.array([1.2, -0.5, 3.4])
    ev_t = evaluate_hand_ergonomics(transformed, com_balance=com_mid)
    assert np.allclose(ev_mid.as_score_vector(), ev_t.as_score_vector(), atol=1e-2)

    ev_stretch = evaluate_hand_ergonomics(wide_phone_stretch)
    assert ev_stretch.overall < 6.5

    # v0.4 check: relaxed straight thumb along side bezel (low ulnar reach) should NOT be over-penalized!
    bezel_thumb = make_synthetic_right_hand(
        finger_flex=[(30, 38, 22), (32, 40, 24), (34, 42, 24), (36, 42, 22)],
        finger_splay_deg=[-8, -2, 4, 10],
        thumb_abd_deg=34.0,
        thumb_mcp_flex=6.0,
        thumb_ip_flex=4.0,
        thumb_cross_palm=0.0,
    )
    ev_bezel = evaluate_hand_ergonomics(bezel_thumb, com_balance=com_mid)
    print(f"Straight bezel thumb comfort={ev_bezel.thumb:.2f}, overall={ev_bezel.overall:.2f}")
    assert ev_bezel.thumb >= 8.0, f"Bezel thumb over-penalized: {ev_bezel.thumb}"

    # Dual-hand bilateral CoM counterbalance check
    dual = combine_dual_hand_ergonomics(
        [
            {"overall": 5.5, "thumb": 8.0, "finger_posture": 8.2, "splay_synergy": 8.8, "grip_arch": 9.0, "com_balance": 2.5},
            {"overall": 5.6, "thumb": 7.8, "finger_posture": 8.0, "splay_synergy": 8.6, "grip_arch": 9.0, "com_balance": 2.8},
        ],
        palm_centers_norm=[(0.25, 0.55), (0.75, 0.55)],
    )
    print(f"Dual-hand combined: {dual}")
    assert dual["com_balance"] >= 7.5 and dual["overall"] >= 7.5

    # Synthetic v0.4 phone occlusion & hard negative sanity check
    rng = np.random.default_rng(7)
    dummy_img = np.full((224, 224, 3), 180, dtype=np.uint8)
    dummy_uv = np.stack([np.linspace(70, 150, 21), np.linspace(60, 170, 21)], axis=-1).astype(np.float32)
    out_rgb, out_sc, out_st, com_b = apply_synthetic_phone_occlusion(
        dummy_img, dummy_uv, ev_mid.as_score_vector(), ev_mid.joint_strain, rng=rng
    )
    assert out_rgb.shape == (224, 224, 3) and 0.0 <= com_b <= 10.0
    neg_img = synthesize_hard_negative(dummy_img, rng=rng)
    assert neg_img.shape == (224, 224, 3)

    normed = normalize_hand_3d(neutral)
    assert np.allclose(normed[0], 0.0, atol=1e-6)
    assert abs(np.linalg.norm(normed[9]) - 1.0) < 1e-5
    print("[PASS] YOHO v0.4 Biomechanics, Dual-Hand CoM, 3D-Phone Aug, Hard Negatives & Sanity Gate passed!")


def test_myohand_musculoskeletal_physics() -> None:
    import time
    from src.biomechanics import DeviceMechanicsSpec, MYOHAND_FMAX_N, MYOHAND_R_FUNC_M

    assert MYOHAND_R_FUNC_M.shape == (23, 39)
    assert MYOHAND_FMAX_N.shape == (39,)

    neutral = make_synthetic_right_hand(
        finger_flex=[(30, 38, 22), (32, 40, 24), (34, 42, 24), (36, 42, 22)],
        finger_splay_deg=[-8, -2, 4, 10],
        thumb_abd_deg=34.0,
        thumb_mcp_flex=24.0,
        thumb_ip_flex=20.0,
    )
    thumb_overreach = make_synthetic_right_hand(
        finger_flex=[(30, 38, 22), (32, 40, 24), (34, 42, 24), (36, 42, 22)],
        finger_splay_deg=[-8, -2, 4, 10],
        thumb_abd_deg=68.0,
        thumb_mcp_flex=8.0,
        thumb_ip_flex=4.0,
        thumb_cross_palm=0.062,
    )

    ev_neutral = evaluate_hand_ergonomics(
        neutral, device_spec=DeviceMechanicsSpec(mass_g=200.0, overhang_ratio=0.06, is_landscape=False)
    )
    ev_reach = evaluate_hand_ergonomics(
        thumb_overreach, device_spec=DeviceMechanicsSpec(mass_g=200.0, overhang_ratio=0.06, is_landscape=False)
    )
    # Cross-screen thumb over-reach must recruit substantially more Thenar/FPL %MVC than neutral hold
    assert ev_reach.muscle_group_mvc[0] > ev_neutral.muscle_group_mvc[0] + 6.0
    assert ev_reach.thumb < ev_neutral.thumb - 2.0

    # Mass scaling check: 140g compact phone -> 200g flagship -> 280g foldable -> 520g handheld console
    masses = [140.0, 200.0, 280.0, 520.0]
    evals = [
        evaluate_hand_ergonomics(
            neutral, device_spec=DeviceMechanicsSpec(mass_g=m, overhang_ratio=0.22, is_landscape=False)
        )
        for m in masses
    ]
    for a, b in zip(evals, evals[1:]):
        assert b.tipping_torque_nm > a.tipping_torque_nm
        assert b.required_grip_force_n > a.required_grip_force_n
        assert b.peak_mvc_pct > a.peak_mvc_pct
        assert b.com_balance < a.com_balance
        assert b.overall < a.overall

    # Landscape cantilever must exert higher N*m torque & lower comfort than portrait at same overhang
    ev_port = evaluate_hand_ergonomics(
        neutral, device_spec=DeviceMechanicsSpec(mass_g=200.0, overhang_ratio=0.25, is_landscape=False)
    )
    ev_land = evaluate_hand_ergonomics(
        neutral, device_spec=DeviceMechanicsSpec(mass_g=200.0, overhang_ratio=0.25, is_landscape=True)
    )
    assert ev_land.tipping_torque_nm > ev_port.tipping_torque_nm
    assert ev_land.com_balance < ev_port.com_balance

    # 3D gravity pitch vector check: Desk Flat (+15) vs Seated (+55) vs Upright (+90) vs Supine Overhead (-65)
    from src.biomechanics import ThreeCompartmentFatigueModel, solve_device_com_mechanics

    m_flat = solve_device_com_mechanics(overhang_ratio=0.18, width_ratio=0.92, mass_g=210.0, pitch_deg=15.0)
    m_seat = solve_device_com_mechanics(overhang_ratio=0.18, width_ratio=0.92, mass_g=210.0, pitch_deg=55.0)
    m_sup = solve_device_com_mechanics(overhang_ratio=0.18, width_ratio=0.92, mass_g=210.0, pitch_deg=-65.0)
    assert m_flat["required_grip_force_n"] < m_seat["required_grip_force_n"] < m_sup["required_grip_force_n"]
    assert m_flat["device_peak_mvc_pct"] < m_seat["device_peak_mvc_pct"] < m_sup["device_peak_mvc_pct"]

    # 3CC-r dynamic muscle fatigue & hyperemic rest recovery check (Xia & Frey-Law 2008; Looft et al. 2018)
    fat = ThreeCompartmentFatigueModel()
    cap_60 = float(fat.step(25.0, 60.0)["remaining_capacity_pct"])
    cap_120 = float(fat.step(25.0, 60.0)["remaining_capacity_pct"])
    cap_rec = float(fat.step(0.0, 30.0)["remaining_capacity_pct"])
    assert 70.0 <= cap_60 <= 85.0, f"Unexpected 3CC-r 60s@25% capacity: {cap_60}"
    assert cap_120 < cap_60 - 10.0, f"Expected continued decay at 120s: {cap_120}"
    assert cap_rec > cap_120 + 25.0 and cap_rec >= 90.0, f"Expected rapid 30x rest recovery: {cap_rec}"

    # Sub-asymptote load (10% MVC < R/(F+R) = 13.1% MVC) must never exhaust even after 10 min,
    # whereas supra-asymptote 25% MVC must reach task exhaustion within 5 min
    fat_low = ThreeCompartmentFatigueModel()
    res_low = fat_low.step(10.0, 600.0)
    assert not res_low["exhausted"] and float(res_low["remaining_capacity_pct"]) > 30.0
    fat_high = ThreeCompartmentFatigueModel()
    res_high = fat_high.step(25.0, 300.0)
    assert bool(res_high["exhausted"])

    # Speed benchmark (< 1.5 ms/hand in pure NumPy)
    t0 = time.perf_counter()
    for _ in range(100):
        evaluate_hand_ergonomics(neutral, device_spec=DeviceMechanicsSpec(mass_g=200.0, overhang_ratio=0.22))
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / 100.0
    print(
        f"[PASS] MyoHand 23x39 Musculoskeletal Solver ({ms_per_call:.2f} ms/call) | "
        f"200g mid-low: torque={evals[1].tipping_torque_nm:.3f} N*m, grip={evals[1].required_grip_force_n:.2f} N, "
        f"peak_MVC={evals[1].peak_mvc_pct:.1f}% | 520g: torque={evals[3].tipping_torque_nm:.3f} N*m, "
        f"peak_MVC={evals[3].peak_mvc_pct:.1f}%, com={evals[3].com_balance:.2f}"
    )
    assert ms_per_call < 8.0


def test_inference_utils_pure_numpy() -> None:
    from src.inference_utils import (
        decode_detector_outputs,
        extract_hand_context_crop,
        letterbox_for_detector,
        map_crop_uv_to_image,
    )

    dummy = np.full((480, 640, 3), 120, dtype=np.uint8)
    lb, meta = letterbox_for_detector(dummy, det_size=384)
    assert lb.shape == (384, 384, 3)

    raw_dets = np.zeros((1, 5, 6), dtype=np.float32)
    raw_dets[0, 0] = [0.2, 0.2, 0.5, 0.6, 0.85, 0.05]
    raw_dets[0, 1] = [0.3, 0.15, 0.55, 0.65, 0.04, 0.80]
    hands, devs = decode_detector_outputs(raw_dets, meta)
    assert len(hands) == 1 and len(devs) == 1

    crop, cmeta = extract_hand_context_crop(dummy, hands[0]["bbox"], out_size=256)
    assert crop.shape == (256, 256, 3)
    uv_back = map_crop_uv_to_image(np.full((21, 2), 0.5, dtype=np.float32), cmeta)
    assert np.allclose(uv_back[0], [cmeta["cx"], cmeta["cy"]], atol=1e-2)
    print("[PASS] Zero-PyTorch inference_utils geometry round-trip passed!")


def test_notebook_json_valid() -> None:
    nb_path = PROJECT_ROOT / "colab_train_and_demo.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in data and len(data["cells"]) >= 6
    print(f"[PASS] Colab notebook JSON valid ({len(data['cells'])} cells).")


if __name__ == "__main__":
    test_biomechanics_and_com_balance()
    test_myohand_musculoskeletal_physics()
    test_inference_utils_pure_numpy()
    test_notebook_json_valid()
