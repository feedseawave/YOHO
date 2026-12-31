"""Musculoskeletal 0-10 hand grasp ergonomic comfort evaluator (YOHO v1.0 — MyoHand 39-Muscle Equilibrium).

Integrates `src/biomechanics.py` (23-DoF x 39-Muscle MyoHand moment arms & isometric forces from
OpenSim MoBL-ARMS / Holzbaur et al. 2005 / MyoSuite Apache-2.0 + Crowninshield & Brand 1981 minimum-fatigue
static muscle recruitment + Newtonian device tipping torque `tau = m * g * d_perp` [N*m]).

Joint indexing follows the standard FreiHAND / COCO-WholeBody 21-joint convention:
    0: Wrist
    1-4:   Thumb  (CMC, MCP, IP, Tip)
    5-8:   Index  (MCP, PIP, DIP, Tip)
    9-12:  Middle (MCP, PIP, DIP, Tip)
    13-16: Ring   (MCP, PIP, DIP, Tip)
    17-20: Pinky  (MCP, PIP, DIP, Tip)

All comfort scores are reported on a 0.0 to 10.0 scale:
    8.0 - 10.0 : Effortless / low %MVC neutral functional grasp (< ~8% peak MVC)
    6.0 -  7.9 : Comfortable / mild active %MVC stabilization
    4.0 -  5.9 : Moderate muscle recruitment (%MVC > 15% Rohmert fatigue threshold) or ROM offset
    0.0 -  3.9 : High musculoskeletal load / rapid localized fatigue or tipping torque risk
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .biomechanics import (
    DEFAULT_DEVICE_MASS_G,
    MUSCLE_GROUP_LABELS,
    MUSCLE_GROUP_NAMES,
    DeviceMechanicsSpec,
    MusculoskeletalSolution,
    _palm_frame,
    _safe_norm,
    _signed_flexion_deg,
    solve_device_com_mechanics,
    solve_grasp_musculoskeletal_load,
)

JOINT_NAMES: List[str] = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

HAND_BONES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm MCP arch
]

SUBSCORE_NAMES: List[str] = [
    "overall",        # 0-10 overall musculoskeletal grasp comfort
    "thumb",          # 0-10 thumb CMC/MCP/IP & thenar/FPL/EPL comfort
    "finger_posture", # 0-10 four-finger FDS/FDP/EDC & ROM comfort
    "splay_synergy",  # 0-10 interosseous abduction & FDP/EDC quadriga tendon comfort
    "grip_arch",      # 0-10 palmar arch opposition & force-closure stability
    "com_balance",    # 0-10 Newtonian CoM anti-tipping torque & wrist/grip load comfort
]

SUBSCORE_LABELS: Dict[str, str] = {
    "overall": "Overall Grasp Comfort",
    "thumb": "Thumb Load & Reach Comfort",
    "finger_posture": "Four-Finger Posture & Flexors",
    "splay_synergy": "Intrinsic Splay & Tendon Synergy",
    "grip_arch": "Palm Arch & Force Closure",
    "com_balance": "CoM Torque & Wrist Balance",
}


@dataclass
class ErgonomicEvaluation:
    """Structured 0-10 musculoskeletal comfort & %MVC activation result for a 3D hand grasp."""

    overall: float                     # 0-10
    thumb: float                       # 0-10
    finger_posture: float              # 0-10
    splay_synergy: float               # 0-10
    grip_arch: float                   # 0-10
    com_balance: float                 # 0-10 (defaults to 8.5 neutral prior if bare hand / unknown object)
    joint_strain: np.ndarray           # (21,) in [0, 1], combined tissue + muscle reaction load
    diagnostics: Dict[str, float]
    muscle_group_mvc: np.ndarray = field(
        default_factory=lambda: np.zeros(len(MUSCLE_GROUP_NAMES), dtype=np.float32)
    )                                  # (6,) %MVC [0, 100] across MUSCLE_GROUP_NAMES
    tipping_torque_nm: float = 0.0     # Gravitational overturning torque [N*m]
    lever_arm_mm: float = 0.0          # Effective CoM lever arm [mm]
    required_grip_force_n: float = 0.0 # Required normal anti-slip + anti-tipping grip force [N]
    peak_mvc_pct: float = 0.0          # Peak %MVC across all 39 MyoHand muscles [0, 100]

    def as_score_vector(self) -> np.ndarray:
        """Return [overall, thumb, finger_posture, splay_synergy, grip_arch, com_balance] in [0, 10]."""
        return np.array(
            [
                self.overall,
                self.thumb,
                self.finger_posture,
                self.splay_synergy,
                self.grip_arch,
                self.com_balance,
            ],
            dtype=np.float32,
        )


def normalize_hand_3d(xyz: np.ndarray) -> np.ndarray:
    """Normalize 21x3 camera-frame coordinates to wrist-centered, palm-scale-invariant 3D."""
    pts = np.asarray(xyz, dtype=np.float64)
    assert pts.shape == (21, 3), f"Expected (21, 3), got {pts.shape}"
    centered = pts - pts[0:1]
    palm_scale = _safe_norm(centered[9])
    return (centered / palm_scale).astype(np.float32)


def compute_com_balance_score(
    overhang_ratio: float,
    width_ratio: float = 0.92,
    is_landscape: bool = False,
    mass_g: float = DEFAULT_DEVICE_MASS_G,
    com_shift_ratio: float = 0.0,
    bilateral_support: float = 0.0,
) -> float:
    """Compute 0-10 Newtonian CoM torque balance & 39-muscle recruitment comfort for handheld devices."""
    res = solve_device_com_mechanics(
        overhang_ratio=overhang_ratio,
        width_ratio=width_ratio,
        is_landscape=is_landscape,
        mass_g=mass_g,
        com_shift_ratio=com_shift_ratio,
        bilateral_support=bilateral_support,
    )
    return float(res["com_balance"])


def check_hand_skeleton_sanity(xyz: np.ndarray, handedness: str = "right") -> Tuple[bool, str]:
    """Validate whether a predicted 3D 21-joint skeleton is anatomically plausible."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return False, "invalid_shape_or_nan"

    palm_len = float(np.linalg.norm(pts[9] - pts[0]))
    if palm_len < 1e-4:
        return False, "zero_palm_length"

    palm_width = float(np.linalg.norm(pts[5] - pts[17])) / palm_len
    if palm_width < 0.30 or palm_width > 1.25:
        return False, f"collapsed_palm_width ({palm_width:.2f})"

    # Guard against collinear wrist-index-pinky palm degeneracy (cross product collapsing _palm_frame)
    palm_cross_area = float(np.linalg.norm(np.cross(pts[5] - pts[0], pts[17] - pts[0]))) / (palm_len * palm_len)
    if palm_cross_area < 0.12:
        return False, f"degenerate_collinear_palm ({palm_cross_area:.3f})"

    for name, chain in [
        ("index", (5, 6, 7, 8)),
        ("middle", (9, 10, 11, 12)),
        ("ring", (13, 14, 15, 16)),
        ("pinky", (17, 18, 19, 20)),
    ]:
        flen = sum(float(np.linalg.norm(pts[chain[k + 1]] - pts[chain[k]])) for k in range(3)) / palm_len
        if flen < 0.42 or flen > 1.65:
            return False, f"distorted_{name}_length ({flen:.2f})"

    _, _, e_palmar = _palm_frame(pts, handedness=handedness)
    neg_count = 0
    for w, mcp, pip in [(0, 5, 6), (0, 9, 10), (0, 13, 14), (0, 17, 18)]:
        if _signed_flexion_deg(pts[w], pts[mcp], pts[pip], e_palmar) < -25.0:
            neg_count += 1
    if neg_count >= 3:
        return False, "suspected_z_flip_hyperextension"

    return True, "ok"


def combine_overall_comfort(
    thumb: float,
    finger_posture: float,
    splay_synergy: float,
    grip_arch: float,
    com_balance: Optional[float] = None,
) -> float:
    """Compute overall 0-10 comfort score with weakest-link neuromuscular bottleneck principle."""
    if com_balance is None:
        subscores = [thumb, finger_posture, splay_synergy, grip_arch]
        weighted_avg = (
            0.32 * thumb
            + 0.32 * finger_posture
            + 0.20 * splay_synergy
            + 0.16 * grip_arch
        )
        bottleneck = min(subscores)
        return float(np.clip(0.75 * weighted_avg + 0.25 * bottleneck, 0.0, 10.0))

    subscores = [thumb, finger_posture, splay_synergy, grip_arch, com_balance]
    weighted_avg = (
        0.22 * thumb
        + 0.22 * finger_posture
        + 0.16 * splay_synergy
        + 0.10 * grip_arch
        + 0.30 * com_balance
    )
    bottleneck = min(subscores)
    return float(np.clip(0.68 * weighted_avg + 0.32 * bottleneck, 0.0, 10.0))


def evaluate_hand_ergonomics(
    xyz: np.ndarray,
    handedness: str = "right",
    com_balance: Optional[float] = None,
    device_spec: Optional[DeviceMechanicsSpec] = None,
) -> ErgonomicEvaluation:
    """Compute 0-10 musculoskeletal comfort scores, 6-group %MVC activations, N*m torque, and 21-joint load."""
    sol: MusculoskeletalSolution = solve_grasp_musculoskeletal_load(
        xyz=xyz,
        handedness=handedness,
        device_spec=device_spec,
        com_balance_override=com_balance,
    )
    return ErgonomicEvaluation(
        overall=sol.overall,
        thumb=sol.thumb,
        finger_posture=sol.finger_posture,
        splay_synergy=sol.splay_synergy,
        grip_arch=sol.grip_arch,
        com_balance=sol.com_balance,
        joint_strain=sol.joint_strain,
        diagnostics=sol.diagnostics,
        muscle_group_mvc=sol.muscle_group_mvc,
        tipping_torque_nm=sol.tipping_torque_nm,
        lever_arm_mm=sol.lever_arm_mm,
        required_grip_force_n=sol.required_grip_force_n,
        peak_mvc_pct=sol.peak_mvc_pct,
    )


def comfort_level(score: float) -> Tuple[str, str]:
    if score >= 8.0:
        return "Very Comfortable (Effortless <8% MVC Equilibrium)", "#16a34a"
    if score >= 6.0:
        return "Comfortable (Mild Active Stabilization)", "#65a30d"
    if score >= 4.0:
        return "Moderate Strain (>15% MVC Fatigue / Torque Offset)", "#d97706"
    return "High Strain Risk (High %MVC Recruitment / Over-Torque)", "#dc2626"


def generate_ergonomic_advice(
    scores: Dict[str, float],
    mechanics: Optional[Dict[str, float]] = None,
) -> List[str]:
    advice: List[str] = []
    if scores.get("com_balance", 10.0) < 6.5:
        torque_txt = ""
        if mechanics and mechanics.get("tipping_torque_nm", 0.0) > 0.001:
            torque_txt = (
                f" (estimated tipping torque {mechanics['tipping_torque_nm']:.3f} N·m, "
                f"anti-slip clamp ~{mechanics.get('required_grip_force_n', 0.0):.1f} N)"
            )
        advice.append(
            f"Grip center is offset from the device Center of Mass{torque_txt}, elevating wrist extensor/ulnar "
            "stabilizers (ECR/ECU/FCU) and extrinsic clamping effort. Shift grip closer to device CoM or reduce top-heavy mass asymmetry."
        )
    if scores["thumb"] < 6.5:
        advice.append(
            "Elevated thumb musculoskeletal load across Thenar (OP/APL/EPB) or FPL/EPL (wide abduction or cross-screen reach). "
            "Consider narrowing effective grip width or moving frequent touch targets closer to the natural thumb sweep arc."
        )
    if scores["finger_posture"] < 6.5:
        advice.append(
            "Four-finger joints deviate from neutral functional resting ROM, increasing passive capsule tension and FDS/FDP/EDC effort. "
            "Consider refining rear contour curvature and grip thickness."
        )
    if scores["splay_synergy"] < 6.5:
        advice.append(
            "Elevated intrinsic interosseous splay or FDP/EDC quadriga divergence (typical of ulnar pinky-shelf ADM/FDS5 fatigue). "
            "Consider improving side-edge friction so the fifth digit does not bear vertical device weight alone."
        )
    if scores["grip_arch"] < 6.5:
        advice.append(
            "Suboptimal palmar arch opposition (pinch-dominant or over-spanned aperture), increasing FDI/lumbrical pinch concentration. "
            "Increase palm cradle contact area to distribute normal clamping force."
        )
    if not advice:
        advice.append(
            "Grasp stays within the low-%MVC aerobic endurance zone (<8-10% MVC) with balanced CoM torque and neutral joint alignment."
        )
    return advice


def combine_dual_hand_ergonomics(
    hand_scores: List[Dict[str, float]],
    palm_centers_norm: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Combine two single-hand 0-10 evaluations into a bilaterally supported dual-hand musculoskeletal report."""
    if not hand_scores:
        return {k: 0.0 for k in SUBSCORE_NAMES}
    if len(hand_scores) == 1:
        return dict(hand_scores[0])

    s1, s2 = hand_scores[0], hand_scores[1]

    support_bonus = 1.0
    if palm_centers_norm is not None and len(palm_centers_norm) >= 2:
        dx = abs(palm_centers_norm[0][0] - palm_centers_norm[1][0])
        dy = abs(palm_centers_norm[0][1] - palm_centers_norm[1][1])
        sep = math.hypot(dx, dy)
        support_bonus = float(np.clip((sep - 0.06) / 0.16, 0.35, 1.0))

    raw_com = max(s1["com_balance"], s2["com_balance"])
    dual_com = float(np.clip(raw_com + support_bonus * (9.5 - raw_com) * 0.78, raw_com, 9.6))

    merged: Dict[str, float] = {}
    for key in ("thumb", "finger_posture", "splay_synergy", "grip_arch"):
        v1, v2 = s1[key], s2[key]
        merged[key] = round(float(0.65 * (0.5 * (v1 + v2)) + 0.35 * min(v1, v2)), 1)
    merged["com_balance"] = round(dual_com, 1)

    overall = combine_overall_comfort(
        merged["thumb"],
        merged["finger_posture"],
        merged["splay_synergy"],
        merged["grip_arch"],
        com_balance=merged["com_balance"],
    )
    merged["overall"] = round(overall, 1)
    return merged


__all__ = [
    "DEFAULT_DEVICE_MASS_G",
    "DeviceMechanicsSpec",
    "ErgonomicEvaluation",
    "HAND_BONES",
    "JOINT_NAMES",
    "MUSCLE_GROUP_LABELS",
    "MUSCLE_GROUP_NAMES",
    "MusculoskeletalSolution",
    "SUBSCORE_LABELS",
    "SUBSCORE_NAMES",
    "check_hand_skeleton_sanity",
    "combine_dual_hand_ergonomics",
    "combine_overall_comfort",
    "comfort_level",
    "compute_com_balance_score",
    "evaluate_hand_ergonomics",
    "generate_ergonomic_advice",
    "normalize_hand_3d",
    "solve_device_com_mechanics",
    "solve_grasp_musculoskeletal_load",
]
