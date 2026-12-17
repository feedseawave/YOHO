"""Biomechanical 0-10 hand grasp ergonomic comfort evaluator (YOHO v0.4 with Dual-Hand & CoM Torque).

Joint indexing follows the standard FreiHAND / MediaPipe 21-joint convention:
    0: Wrist
    1-4:   Thumb  (CMC, MCP, IP, Tip)
    5-8:   Index  (MCP, PIP, DIP, Tip)
    9-12:  Middle (MCP, PIP, DIP, Tip)
    13-16: Ring   (MCP, PIP, DIP, Tip)
    17-20: Pinky  (MCP, PIP, DIP, Tip)

All comfort scores are reported on a 0.0 to 10.0 scale:
    8.0 - 10.0 : Very comfortable / balanced functional hold
    6.0 -  7.9 : Comfortable / mild effort
    4.0 -  5.9 : Mild-to-moderate strain / top-heavy or awkward grip
    0.0 -  3.9 : High strain / discomfort risk
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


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
    "overall",        # 0-10 overall grasp comfort (hand biomechanics + CoM torque balance)
    "thumb",          # 0-10 thumb abduction / extension / over-reach comfort
    "finger_posture", # 0-10 four-finger joint ROM & neutral posture comfort
    "splay_synergy",  # 0-10 inter-finger splay & tendon synergy / pinky-shelf comfort
    "grip_arch",      # 0-10 palm arch & functional opposition stability comfort
    "com_balance",    # 0-10 hand-to-device Center-of-Mass balance / anti-tipping torque comfort
]

SUBSCORE_LABELS: Dict[str, str] = {
    "overall": "Overall Grasp Comfort",
    "thumb": "Thumb Load & Reach Comfort",
    "finger_posture": "Four-Finger Joint Posture",
    "splay_synergy": "Finger Splay & Synergy",
    "grip_arch": "Palm Arch & Grip Stability",
    "com_balance": "CoM Torque & Tipping Balance",
}


@dataclass
class ErgonomicEvaluation:
    """Structured 0-10 ergonomic comfort result for a 3D hand pose (+ optional device CoM balance)."""

    overall: float            # 0-10
    thumb: float              # 0-10
    finger_posture: float     # 0-10
    splay_synergy: float      # 0-10
    grip_arch: float          # 0-10
    com_balance: float        # 0-10 (defaults to 8.5 neutral prior if bare hand / unknown object)
    joint_strain: np.ndarray  # (21,) in [0, 1], higher = more strain/discomfort
    diagnostics: Dict[str, float]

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


def _safe_norm(v: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.linalg.norm(v)) + eps


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    un = _normalize(u)
    vn = _normalize(v)
    cos_val = float(np.clip(np.dot(un, vn), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _zone_penalty(
    value: float,
    low: float,
    high: float,
    low_span: float,
    high_span: float,
    power: float = 1.6,
    low_weight: float = 1.0,
    high_weight: float = 1.0,
) -> float:
    """Non-linear ergonomic discomfort penalty in [0, 1]."""
    if value < low:
        ratio = (low - value) / max(low_span, 1e-6)
        return float(np.clip(low_weight * (ratio ** power), 0.0, 1.0))
    if value > high:
        ratio = (value - high) / max(high_span, 1e-6)
        return float(np.clip(high_weight * (ratio ** power), 0.0, 1.0))
    return 0.0


def normalize_hand_3d(xyz: np.ndarray) -> np.ndarray:
    """Normalize 21x3 camera-frame coordinates to wrist-centered, palm-scale-invariant 3D."""
    pts = np.asarray(xyz, dtype=np.float64)
    assert pts.shape == (21, 3), f"Expected (21, 3), got {pts.shape}"
    centered = pts - pts[0:1]
    palm_scale = _safe_norm(centered[9])
    return (centered / palm_scale).astype(np.float32)


def _palm_frame(pts: np.ndarray, handedness: str = "right") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute an orthonormal palm coordinate frame (e_radial, e_forward, e_palmar)."""
    e_forward = _normalize(pts[9] - pts[0])
    v_index = pts[5] - pts[0]
    v_pinky = pts[17] - pts[0]
    e_palmar = _normalize(np.cross(v_index, v_pinky))
    if handedness.lower() == "left":
        e_palmar = -e_palmar
    e_radial = _normalize(np.cross(e_palmar, e_forward))
    if np.dot(e_radial, pts[5] - pts[17]) < 0:
        e_radial = -e_radial
    return e_radial, e_forward, e_palmar


def _signed_flexion_deg(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    palmar_dir: np.ndarray,
) -> float:
    u = _normalize(b - a)
    v = _normalize(c - b)
    mag = _angle_deg(u, v)
    v_perp = v - np.dot(v, u) * u
    if np.linalg.norm(v_perp) < 1e-6:
        return 0.0
    sign = 1.0 if np.dot(v_perp, palmar_dir) >= 0.0 else -1.0
    return sign * mag


def compute_com_balance_score(
    overhang_ratio: float,
    width_ratio: float = 1.0,
    is_landscape: bool = False,
) -> float:
    """Compute 0-10 Center-of-Mass balance & anti-tipping torque comfort for handheld devices.

    Works for BOTH:
      - Portrait holds (`is_landscape=False`): vertical top-heavy overhang above grip center.
      - Landscape holds (`is_landscape=True`): lateral cantilever overhang (holding one side
        of a horizontal phone so the rest acts like a lever arm under gravity!) or awkward
        bottom-tray overhang.
    """
    if is_landscape:
        # Horizontal cantilever lever arm acts perpendicular to gravity -> sharper discomfort!
        p_torque = _zone_penalty(
            abs(overhang_ratio),
            low=0.0,
            high=0.11,
            low_span=0.10,
            high_span=0.25,
            power=1.40,
            low_weight=1.0,
            high_weight=1.25,
        )
    else:
        p_torque = _zone_penalty(
            overhang_ratio,
            low=-0.16,
            high=0.14,
            low_span=0.34,
            high_span=0.30,
            power=1.45,
            low_weight=0.90,
            high_weight=1.15,
        )
    p_width = _zone_penalty(
        width_ratio,
        low=0.65,
        high=1.18,
        low_span=0.45,
        high_span=0.55,
        power=1.5,
        low_weight=0.55,
        high_weight=0.95,
    )
    strain = float(np.clip(0.82 * p_torque + 0.18 * p_width, 0.0, 1.0))
    return round(float(np.clip(10.0 * (1.0 - strain), 0.0, 10.0)), 3)


def check_hand_skeleton_sanity(xyz: np.ndarray, handedness: str = "right") -> Tuple[bool, str]:
    """Validate whether a predicted 3D 21-joint skeleton (e.g. from MediaPipe) is anatomically plausible."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return False, "invalid_shape_or_nan"

    palm_len = float(np.linalg.norm(pts[9] - pts[0]))
    if palm_len < 1e-4:
        return False, "zero_palm_length"

    # Palm width (index MCP to pinky MCP) should be ~0.40 - 1.10 * palm_len
    palm_width = float(np.linalg.norm(pts[5] - pts[17])) / palm_len
    if palm_width < 0.30 or palm_width > 1.25:
        return False, f"collapsed_palm_width ({palm_width:.2f})"

    # Check total bone length of each of the 4 fingers relative to palm_len (anatomically ~0.55 - 1.45)
    for name, chain in [
        ("index", (5, 6, 7, 8)),
        ("middle", (9, 10, 11, 12)),
        ("ring", (13, 14, 15, 16)),
        ("pinky", (17, 18, 19, 20)),
    ]:
        flen = sum(float(np.linalg.norm(pts[chain[k + 1]] - pts[chain[k]])) for k in range(3)) / palm_len
        if flen < 0.42 or flen > 1.65:
            return False, f"distorted_{name}_length ({flen:.2f})"

    # Check if index & pinky MCPs are abnormally stacked on top of each other in 3D or 2D collapse
    # Also check extreme simultaneous backward bending across 3+ fingers (classic Z-flip artifact!)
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
    """Compute overall 0-10 comfort score with weakest-link bottleneck principle."""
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

    # When holding a device, top-heavy CoM imbalance is a major comfort driver!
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
) -> ErgonomicEvaluation:
    """Compute 0-10 biomechanical grasp comfort scores and 21-joint strain map."""
    pts = np.asarray(xyz, dtype=np.float64)
    assert pts.shape == (21, 3), f"Expected (21, 3), got {pts.shape}"

    palm_scale = _safe_norm(pts[9] - pts[0])
    e_radial, e_forward, e_palmar = _palm_frame(pts, handedness=handedness)

    joint_strain = np.zeros(21, dtype=np.float64)

    # 1. THUMB COMFORT (0-10)
    v_thumb_meta = pts[2] - pts[1]
    v_index_meta = pts[5] - pts[0]
    thumb_abduction = _angle_deg(v_thumb_meta, v_index_meta)
    p_thumb_abd = _zone_penalty(
        thumb_abduction, low=18.0, high=44.0, low_span=18.0, high_span=34.0,
        power=1.6, low_weight=0.85, high_weight=1.15,
    )

    thumb_flex_dir = _normalize(0.65 * (-e_radial) + 0.75 * e_palmar)
    thumb_mcp_flex = _signed_flexion_deg(pts[1], pts[2], pts[3], thumb_flex_dir)
    thumb_ip_flex = _signed_flexion_deg(pts[2], pts[3], pts[4], thumb_flex_dir)

    p_thumb_mcp = _zone_penalty(
        thumb_mcp_flex, low=5.0, high=48.0, low_span=22.0, high_span=42.0,
        power=1.6, low_weight=1.3, high_weight=1.0,
    )
    p_thumb_ip = _zone_penalty(
        thumb_ip_flex, low=-2.0, high=45.0, low_span=22.0, high_span=48.0,
        power=1.6, low_weight=1.3, high_weight=1.0,
    )

    # Cross-palm thumb over-reach (e.g. stretching thumb to limit across a screen!)
    # Tightened in v0.3: reaching past index MCP toward middle/ring fingers strongly loads TMC/MCP!
    thumb_tip_rel = (pts[4] - pts[5]) / palm_scale
    ulnar_reach = float(np.dot(thumb_tip_rel, -e_radial))
    p_thumb_reach = _zone_penalty(
        ulnar_reach, low=-1.25, high=0.12, low_span=0.50, high_span=0.42,
        power=1.55, low_weight=0.95, high_weight=1.35,
    )

    # Detect locked-straight hyper-stretched thumb ONLY when combined with cross-palm reach or wide abduction.
    # A relaxed straight thumb resting vertically along the side bezel (ulnar_reach < 0, abd ~ 35 deg) is comfortable!
    thumb_bone_sum = (
        float(np.linalg.norm(pts[2] - pts[1]))
        + float(np.linalg.norm(pts[3] - pts[2]))
        + float(np.linalg.norm(pts[4] - pts[3]))
    ) + 1e-8
    thumb_straightness = float(np.linalg.norm(pts[4] - pts[1])) / thumb_bone_sum
    p_thumb_stretch_raw = _zone_penalty(
        thumb_straightness, low=0.45, high=0.93, low_span=0.25, high_span=0.07,
        power=1.4, low_weight=0.8, high_weight=1.0,
    )
    reach_gate = float(np.clip((ulnar_reach + 0.04) / 0.22, 0.0, 1.0))
    abd_gate = float(np.clip((thumb_abduction - 48.0) / 22.0, 0.0, 1.0))
    stretch_gate = max(reach_gate, 0.75 * abd_gate)
    p_thumb_stretch = p_thumb_stretch_raw * stretch_gate

    joint_strain[1] = np.clip(0.60 * p_thumb_abd + 0.40 * p_thumb_reach, 0.0, 1.0)
    joint_strain[2] = np.clip(0.45 * p_thumb_mcp + 0.30 * p_thumb_abd + 0.25 * p_thumb_reach, 0.0, 1.0)
    joint_strain[3] = np.clip(0.50 * p_thumb_ip + 0.35 * p_thumb_reach + 0.15 * p_thumb_stretch, 0.0, 1.0)
    joint_strain[4] = np.clip(0.35 * p_thumb_ip + 0.50 * p_thumb_reach + 0.15 * p_thumb_stretch, 0.0, 1.0)

    thumb_penalties = [p_thumb_abd, p_thumb_mcp, p_thumb_ip, p_thumb_reach, p_thumb_stretch]
    thumb_strain = 0.55 * float(np.mean(thumb_penalties)) + 0.45 * float(np.max(thumb_penalties))
    thumb_score = float(np.clip(10.0 * (1.0 - thumb_strain), 0.0, 10.0))

    # 2. FOUR-FINGER POSTURE COMFORT (0-10)
    finger_chains = [
        ("index",  (0, 5, 6, 7, 8)),
        ("middle", (0, 9, 10, 11, 12)),
        ("ring",   (0, 13, 14, 15, 16)),
        ("pinky",  (0, 17, 18, 19, 20)),
    ]
    finger_strains: List[float] = []
    mcp_flex_list: List[float] = []
    pip_flex_list: List[float] = []

    for _, (w, mcp, pip, dip, tip) in finger_chains:
        flex_mcp = _signed_flexion_deg(pts[w], pts[mcp], pts[pip], e_palmar)
        flex_pip = _signed_flexion_deg(pts[mcp], pts[pip], pts[dip], e_palmar)
        flex_dip = _signed_flexion_deg(pts[pip], pts[dip], pts[tip], e_palmar)

        mcp_flex_list.append(flex_mcp)
        pip_flex_list.append(flex_pip)

        p_mcp = _zone_penalty(
            flex_mcp, low=10.0, high=62.0, low_span=25.0, high_span=38.0,
            power=1.55, low_weight=1.45, high_weight=1.0,
        )
        p_pip = _zone_penalty(
            flex_pip, low=12.0, high=72.0, low_span=25.0, high_span=42.0,
            power=1.55, low_weight=1.50, high_weight=1.0,
        )
        p_dip = _zone_penalty(
            flex_dip, low=0.0, high=52.0, low_span=20.0, high_span=42.0,
            power=1.55, low_weight=1.40, high_weight=0.95,
        )

        joint_strain[mcp] = p_mcp
        joint_strain[pip] = p_pip
        joint_strain[dip] = p_dip
        joint_strain[tip] = 0.5 * p_pip + 0.5 * p_dip

        f_strain = 0.40 * p_mcp + 0.40 * p_pip + 0.20 * p_dip
        finger_strains.append(f_strain)

    finger_posture_strain = 0.65 * float(np.mean(finger_strains)) + 0.35 * float(np.max(finger_strains))
    finger_posture_score = float(np.clip(10.0 * (1.0 - finger_posture_strain), 0.0, 10.0))

    # 3. INTER-FINGER SPLAY & SYNERGY (including Pinky-Shelf detection)
    prox_dirs = [
        _normalize(pts[6] - pts[5]),
        _normalize(pts[10] - pts[9]),
        _normalize(pts[14] - pts[13]),
        _normalize(pts[18] - pts[17]),
    ]
    splay_angles = [
        _angle_deg(prox_dirs[0], prox_dirs[1]),
        _angle_deg(prox_dirs[1], prox_dirs[2]),
        _angle_deg(prox_dirs[2], prox_dirs[3]),
    ]
    splay_penalties = [
        _zone_penalty(a, low=0.0, high=18.0, low_span=10.0, high_span=30.0, power=1.6)
        for a in splay_angles
    ]

    total_flex = [m + p for m, p in zip(mcp_flex_list, pip_flex_list)]
    syn_im = abs(total_flex[0] - total_flex[1])
    syn_mr = abs(total_flex[1] - total_flex[2])
    syn_rp = abs(total_flex[2] - total_flex[3])

    p_syn_im = _zone_penalty(syn_im, low=0.0, high=60.0, low_span=10.0, high_span=75.0, power=1.5)
    p_syn_mr = _zone_penalty(syn_mr, low=0.0, high=38.0, low_span=10.0, high_span=60.0, power=1.55)
    p_syn_rp = _zone_penalty(syn_rp, low=0.0, high=34.0, low_span=10.0, high_span=55.0, power=1.55)

    mcp_indices = [5, 9, 13, 17]
    for i, sp in enumerate(splay_penalties):
        joint_strain[mcp_indices[i]] = np.clip(max(joint_strain[mcp_indices[i]], 0.75 * sp), 0.0, 1.0)
        joint_strain[mcp_indices[i + 1]] = np.clip(max(joint_strain[mcp_indices[i + 1]], 0.75 * sp), 0.0, 1.0)
    joint_strain[13] = np.clip(max(joint_strain[13], 0.70 * max(p_syn_mr, p_syn_rp)), 0.0, 1.0)
    joint_strain[17] = np.clip(max(joint_strain[17], 0.90 * p_syn_rp), 0.0, 1.0)
    joint_strain[18] = np.clip(max(joint_strain[18], 0.80 * p_syn_rp), 0.0, 1.0)

    syn_wavg = 0.18 * p_syn_im + 0.37 * p_syn_mr + 0.45 * p_syn_rp
    syn_term = 0.45 * syn_wavg + 0.55 * max(p_syn_im, p_syn_mr, p_syn_rp)
    splay_synergy_strain = (
        0.50 * (0.55 * float(np.mean(splay_penalties)) + 0.45 * float(np.max(splay_penalties)))
        + 0.50 * syn_term
    )
    splay_synergy_score = float(np.clip(10.0 * (1.0 - splay_synergy_strain), 0.0, 10.0))

    # 4. GRIP ARCH & FUNCTIONAL ENVELOPE COMFORT (0-10)
    tip_indices = [4, 8, 12, 16, 20]
    tip_dists = [float(np.linalg.norm(pts[idx] - pts[0])) / palm_scale for idx in tip_indices]
    mean_tip_wrist_dist = float(np.mean(tip_dists[1:]))

    p_closure = _zone_penalty(
        mean_tip_wrist_dist, low=1.05, high=1.62, low_span=0.45, high_span=0.42,
        power=1.6, low_weight=0.95, high_weight=1.10,
    )
    opp_dist = min(
        float(np.linalg.norm(pts[4] - pts[8])) / palm_scale,
        float(np.linalg.norm(pts[4] - pts[12])) / palm_scale,
    )
    p_aperture = _zone_penalty(
        opp_dist, low=0.22, high=1.25, low_span=0.22, high_span=0.75,
        power=1.5, low_weight=0.65, high_weight=1.10,
    )

    joint_strain[0] = float(np.clip(0.35 * p_closure + 0.35 * p_aperture + 0.30 * thumb_strain, 0.0, 1.0))

    grip_arch_strain = 0.55 * p_closure + 0.45 * p_aperture
    grip_arch_score = float(np.clip(10.0 * (1.0 - grip_arch_strain), 0.0, 10.0))

    # 5. CoM TORQUE BALANCE & OVERALL COMFORT (0-10)
    if com_balance is not None:
        # When top-heavy (low com_balance), wrist & pinky bear extra tipping torque
        torque_strain = float(np.clip(1.0 - com_balance / 10.0, 0.0, 1.0))
        joint_strain[0] = float(np.clip(max(joint_strain[0], 0.85 * torque_strain), 0.0, 1.0))
        joint_strain[17] = float(np.clip(max(joint_strain[17], 0.75 * torque_strain), 0.0, 1.0))
        joint_strain[20] = float(np.clip(max(joint_strain[20], 0.70 * torque_strain), 0.0, 1.0))

    overall_score = combine_overall_comfort(
        thumb_score, finger_posture_score, splay_synergy_score, grip_arch_score, com_balance=com_balance
    )
    reported_com = float(com_balance) if com_balance is not None else 8.5

    diagnostics = {
        "thumb_abduction_deg": round(thumb_abduction, 2),
        "thumb_mcp_flex_deg": round(thumb_mcp_flex, 2),
        "thumb_ip_flex_deg": round(thumb_ip_flex, 2),
        "thumb_ulnar_reach": round(ulnar_reach, 3),
        "max_splay_deg": round(max(splay_angles), 2),
        "ring_pinky_mismatch_deg": round(syn_rp, 2),
        "mean_tip_wrist_dist": round(mean_tip_wrist_dist, 3),
        "thumb_opp_aperture": round(opp_dist, 3),
        "com_balance": round(reported_com, 2),
    }

    return ErgonomicEvaluation(
        overall=round(overall_score, 3),
        thumb=round(thumb_score, 3),
        finger_posture=round(finger_posture_score, 3),
        splay_synergy=round(splay_synergy_score, 3),
        grip_arch=round(grip_arch_score, 3),
        com_balance=round(reported_com, 3),
        joint_strain=joint_strain.astype(np.float32),
        diagnostics=diagnostics,
    )


def comfort_level(score: float) -> Tuple[str, str]:
    if score >= 8.0:
        return "Very Comfortable (Neutral Balanced Grasp)", "#16a34a"
    if score >= 6.0:
        return "Comfortable (Mild Active Effort)", "#65a30d"
    if score >= 4.0:
        return "Mild-to-Moderate Discomfort (Posture / CoM Offset)", "#d97706"
    return "High Strain Risk (Excessive Torque / Over-Reach)", "#dc2626"


def generate_ergonomic_advice(scores: Dict[str, float]) -> List[str]:
    advice: List[str] = []
    if scores.get("com_balance", 10.0) < 6.5:
        advice.append(
            "Grip center is offset from the device Center of Mass (noticeable top-heavy or lateral cantilever tipping torque). "
            "Consider shifting grip closer to device CoM or optimizing weight distribution and side friction."
        )
    if scores["thumb"] < 6.5:
        advice.append(
            "Elevated thumb load (wide abduction or extreme cross-screen reach). "
            "Consider reducing effective grip width or lowering high-frequency one-handed interaction targets."
        )
    if scores["finger_posture"] < 6.5:
        advice.append(
            "Four-finger joints deviate from neutral functional resting ROM (excessive flexion or dorsal hyper-extension). "
            "Consider refining back contour curvature and grip thickness."
        )
    if scores["splay_synergy"] < 6.5:
        advice.append(
            "High inter-finger splay or ring/pinky divergence (typical of pinky-shelf support fatigue). "
            "Consider improving side-edge support and overall balance."
        )
    if scores["grip_arch"] < 6.5:
        advice.append(
            "Insufficient palm-arch support (pinch-dominant or overly rigid hold). "
            "Consider increasing palm contact area for stable load distribution."
        )
    if not advice:
        advice.append(
            "Grasp posture stays close to neutral functional resting alignment with balanced CoM and low joint strain."
        )
    return advice


def combine_dual_hand_ergonomics(
    hand_scores: List[Dict[str, float]],
    palm_centers_norm: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Combine two single-hand 0-10 evaluations into a physically grounded dual-hand comfort report.

    When two hands jointly support a handheld device from opposite sides/bottom (e.g., two-hand
    landscape gaming or two-thumb portrait typing), single-hand cantilever tipping torque is
    counterbalanced by opposing bilateral support while individual joint strains still apply.
    """
    if not hand_scores:
        return {k: 0.0 for k in SUBSCORE_NAMES}
    if len(hand_scores) == 1:
        return dict(hand_scores[0])

    s1, s2 = hand_scores[0], hand_scores[1]

    # Bilateral CoM counterbalance: opposing two-hand support removes most single-hand tipping torque
    support_bonus = 1.0
    if palm_centers_norm is not None and len(palm_centers_norm) >= 2:
        dx = abs(palm_centers_norm[0][0] - palm_centers_norm[1][0])
        dy = abs(palm_centers_norm[0][1] - palm_centers_norm[1][1])
        sep = math.hypot(dx, dy)
        # Opposing separation (typically 0.14 - 0.70 of frame) gives full bilateral torque balance
        support_bonus = float(np.clip((sep - 0.06) / 0.16, 0.35, 1.0))

    raw_com = max(s1["com_balance"], s2["com_balance"])
    dual_com = float(np.clip(raw_com + support_bonus * (9.5 - raw_com) * 0.78, raw_com, 9.6))

    # Subscores combine mean + mild weakest-link emphasis across left & right hands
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
