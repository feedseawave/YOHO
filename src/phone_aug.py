"""Pure NumPy/OpenCV synthetic handheld-smartphone occlusion + CoM torque synthesizer (v0.3).

Supports BOTH:
  - Portrait holds (65%): vertical phone (+/-18 deg), balanced / mid-low / top-heavy bottom holds.
  - Landscape holds (35%): horizontal phone (90 +/-15 deg), covering BOTH:
      (a) Side-edge cantilever holds (thumb reaching horizontally across front screen while
          60-75% of the phone overhangs sideways — high lateral torque!), and
      (b) Wide bottom-tray holds (hand supporting horizontal bottom edge from underneath).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from .ergonomics import combine_overall_comfort, compute_com_balance_score


def _draw_rounded_rect_mask(h: int, w: int, radius: int) -> np.ndarray:
    r = max(1, min(radius, h // 2 - 1, w // 2 - 1))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def _create_phone_texture(ph: int, pw: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a realistic smartphone RGB + alpha texture (works for both portrait & landscape)."""
    short_side = min(ph, pw)
    radius = max(3, int(round(short_side * rng.uniform(0.11, 0.17))))
    alpha = _draw_rounded_rect_mask(ph, pw, radius)

    bezel_px = max(1.5, float(short_side * rng.uniform(0.025, 0.05)))
    dist_in = cv2.distanceTransform(alpha, cv2.DIST_L2, 5)
    inner_f = np.clip((dist_in - bezel_px) / 1.5, 0.0, 1.0)[..., None]

    bezel_palettes = [
        (35, 58, 92),    # midnight / dark blue
        (45, 48, 54),    # graphite
        (170, 175, 182), # silver / titanium
        (25, 25, 28),    # matte black
        (195, 185, 170), # warm starlight
    ]
    bezel_col = np.array(bezel_palettes[int(rng.integers(0, len(bezel_palettes)))], dtype=np.float32)

    style = float(rng.random())
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    yn = yy / max(1.0, ph - 1.0)
    xn = xx / max(1.0, pw - 1.0)

    if style < 0.65:
        # Screen-off dark reflective glass
        base = rng.uniform(10.0, 34.0, size=(1, 1, 3))
        glare_dir = float(rng.uniform(-1.0, 1.0))
        glare_phase = xn * glare_dir + yn * 0.45
        glare = np.exp(-((glare_phase - rng.uniform(-0.2, 0.8)) ** 2) / rng.uniform(0.04, 0.18))
        glare_strength = rng.uniform(12.0, 48.0)
        body = base + glare[..., None] * glare_strength
    elif style < 0.86:
        # Screen-on colorful/light UI
        c1 = rng.uniform(160.0, 245.0, size=(1, 1, 3))
        c2 = rng.uniform(110.0, 210.0, size=(1, 1, 3))
        body = c1 * (1.0 - yn[..., None]) + c2 * yn[..., None]
        for _ in range(int(rng.integers(2, 5))):
            y1 = int(rng.uniform(0.1, 0.75) * ph)
            y2 = min(ph - 2, y1 + int(rng.uniform(0.06, 0.18) * ph))
            x1 = int(rng.uniform(0.08, 0.25) * pw)
            x2 = int(rng.uniform(0.75, 0.92) * pw)
            card_col = rng.uniform(40.0, 240.0, size=(3,))
            body[y1:y2, x1:x2] = 0.5 * body[y1:y2, x1:x2] + 0.5 * card_col
    else:
        # Matte / glass back panel
        base = rng.uniform(35.0, 210.0, size=(1, 1, 3))
        body = base + (0.5 - xn[..., None]) * rng.uniform(-18.0, 18.0)
        cam_w = max(4, int(short_side * 0.34))
        cam_h = max(4, int(short_side * 0.34))
        b_i = int(round(bezel_px))
        body[b_i + 2:min(ph, b_i + 2 + cam_h), b_i + 2:min(pw, b_i + 2 + cam_w)] *= 0.65

    rgb = body * inner_f + bezel_col[None, None, :] * (1.0 - inner_f)
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return rgb, alpha


def apply_synthetic_phone_occlusion(
    img_rgb: np.ndarray,
    uv_px: np.ndarray,
    scores: np.ndarray,
    strain: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    landscape_prob: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Composite a realistic portrait or landscape smartphone onto the hand + exact CoM balance (0-10)."""
    if rng is None:
        rng = np.random.default_rng()

    h, w = img_rgb.shape[:2]
    hand_min = uv_px.min(axis=0)
    hand_max = uv_px.max(axis=0)
    hand_span = max(float(hand_max[0] - hand_min[0]), float(hand_max[1] - hand_min[1]), 40.0)
    grip_center = np.mean(uv_px[[0, 2, 5, 9, 13, 17]], axis=0)

    is_landscape = float(rng.random()) < landscape_prob
    width_ratio = float(rng.uniform(0.62, 1.05))
    short_px = int(np.clip(round(hand_span * width_ratio * 0.78), 28, int(min(w, h) * 0.52)))
    aspect = float(rng.uniform(1.85, 2.25))
    long_px = int(np.clip(round(short_px * aspect), 56, int(max(w, h) * 0.80)))

    if not is_landscape:
        # PORTRAIT MODE (vertical phone)
        pw, ph = short_px, long_px
        r_bucket = float(rng.random())
        if r_bucket < 0.35:
            overhang = float(rng.uniform(-0.08, 0.14))
        elif r_bucket < 0.65:
            overhang = float(rng.uniform(0.14, 0.28))
        else:
            overhang = float(rng.uniform(0.28, 0.46))

        tilt_deg = float(rng.uniform(-18.0, 18.0))
        rad = math.radians(tilt_deg)
        axis_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)  # screen-up

        lateral_dir = uv_px[9] - uv_px[2]
        lat_unit = lateral_dir / (float(np.linalg.norm(lateral_dir)) + 1e-6)
        lat_shift = lat_unit * float(rng.uniform(0.05, 0.22)) * pw

        phone_center = grip_center + axis_vec * (overhang * ph) + lat_shift
        phone_center[0] = float(np.clip(phone_center[0], pw * 0.35, w - pw * 0.35))
        phone_center[1] = float(np.clip(phone_center[1], ph * 0.35, h - ph * 0.35))

        effective_overhang = float(np.dot(phone_center - grip_center, axis_vec)) / max(float(ph), 1.0)
        landscape_side_hold = False
    else:
        # LANDSCAPE MODE (horizontal phone: pw = long_px, ph = short_px)
        pw, ph = long_px, short_px
        tilt_deg = float(rng.uniform(-14.0, 14.0))
        rad = math.radians(tilt_deg)
        horiz_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)  # screen-right
        up_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)    # screen-up

        if float(rng.random()) < 0.65:
            # Mode A: Side-edge cantilever hold (like holding right or left half of landscape phone!)
            landscape_side_hold = True
            # Extend phone away from wrist/palm toward finger direction (left or right)
            finger_dir_x = float(np.mean(uv_px[[8, 12, 16], 0]) - uv_px[0, 0])
            sign = -1.0 if finger_dir_x < 0 else 1.0
            r_b = float(rng.random())
            if r_b < 0.25:
                lat_overhang = float(rng.uniform(0.02, 0.14))   # rare centered hold
            elif r_b < 0.60:
                lat_overhang = float(rng.uniform(0.16, 0.30))   # moderate cantilever
            else:
                lat_overhang = float(rng.uniform(0.30, 0.44))   # heavy cantilever (like 65fd!)

            vert_jitter = float(rng.uniform(-0.18, 0.18)) * ph
            phone_center = grip_center + horiz_vec * (sign * lat_overhang * pw) + up_vec * vert_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.35, w - pw * 0.35))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.35, h - ph * 0.35))
            effective_overhang = abs(float(np.dot(phone_center - grip_center, horiz_vec))) / max(float(pw), 1.0)
        else:
            # Mode B: Bottom-edge wide-tray cradle (like ca93!)
            landscape_side_hold = False
            vert_overhang = float(rng.uniform(0.22, 0.45))
            horiz_jitter = float(rng.uniform(-0.15, 0.15)) * pw
            phone_center = grip_center + up_vec * (vert_overhang * ph) + horiz_vec * horiz_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.35, w - pw * 0.35))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.35, h - ph * 0.35))
            # Wide bottom-tray cradle is unstable -> combine vertical overhang + awkward width ratio
            effective_overhang = abs(float(np.dot(phone_center - grip_center, up_vec))) / max(float(ph), 1.0)
            width_ratio = max(width_ratio, float(rng.uniform(1.10, 1.45)))

    # Render phone & warp onto full image
    phone_rgb, phone_alpha = _create_phone_texture(ph, pw, rng)
    M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), -tilt_deg, 1.0)
    M[0, 2] += phone_center[0] - pw * 0.5
    M[1, 2] += phone_center[1] - ph * 0.5

    warped_rgb = cv2.warpAffine(phone_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    warped_alpha = cv2.warpAffine(phone_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Soft cast shadow behind phone
    sh_dx = int(rng.integers(-10, 11))
    sh_dy = int(rng.integers(2, 12))
    M_sh = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
    shadow_mask = cv2.warpAffine(warped_alpha, M_sh, (w, h), borderValue=0)
    shadow_blur = cv2.GaussianBlur(shadow_mask, (15, 15), 5.0).astype(np.float32) / 255.0
    shadow_strength = float(rng.uniform(0.15, 0.35))

    canvas = img_rgb.astype(np.float32)
    canvas *= (1.0 - shadow_blur[..., None] * shadow_strength)

    # Foreground skin-wrap mask:
    # - Thumb (joints 2, 3, 4 in landscape side-hold; 3, 4 in portrait) sits naturally IN FRONT of screen.
    # - Outer fingertips (8, 12, 16, 20) appear in front ONLY along the outer bezel band!
    fg_mask = np.zeros((h, w), dtype=np.uint8)
    tip_radius = max(3, int(round(hand_span * 0.068)))
    phone_dist_from_edge = cv2.distanceTransform(warped_alpha, cv2.DIST_L2, 5)
    edge_band = max(4.0, short_px * 0.24)

    thumb_fg_joints = (2, 3, 4) if landscape_side_hold else (3, 4)
    for j in (2, 3, 4, 8, 12, 16, 20):
        jx, jy = int(round(uv_px[j, 0])), int(round(uv_px[j, 1]))
        if 0 <= jx < w and 0 <= jy < h:
            if j in thumb_fg_joints or (j not in (2,) and phone_dist_from_edge[jy, jx] <= edge_band):
                r_j = int(round(tip_radius * (1.30 if j in (2, 3, 4) else 0.95)))
                cv2.circle(fg_mask, (jx, jy), r_j, 255, -1, cv2.LINE_AA)

    # Connect thumb bones smoothly in foreground
    thumb_pairs = [(2, 3), (3, 4)] if landscape_side_hold else [(3, 4)]
    for a, b in thumb_pairs:
        pa = (int(round(uv_px[a, 0])), int(round(uv_px[a, 1])))
        pb = (int(round(uv_px[b, 0])), int(round(uv_px[b, 1])))
        cv2.line(fg_mask, pa, pb, 255, max(3, int(tip_radius * 1.5)), cv2.LINE_AA)

    fg_soft = cv2.GaussianBlur(fg_mask, (5, 5), 1.2).astype(np.float32) / 255.0

    eff_alpha = (warped_alpha.astype(np.float32) / 255.0) * (1.0 - 0.90 * fg_soft)
    eff_a3 = eff_alpha[..., None]
    out_rgb = warped_rgb.astype(np.float32) * eff_a3 + canvas * (1.0 - eff_a3)
    out_rgb = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)

    com_bal = compute_com_balance_score(effective_overhang, width_ratio=width_ratio, is_landscape=is_landscape)
    new_scores = scores.copy()
    new_scores[5] = com_bal
    new_scores[0] = combine_overall_comfort(
        float(new_scores[1]),
        float(new_scores[2]),
        float(new_scores[3]),
        float(new_scores[4]),
        com_balance=com_bal,
    )

    new_strain = strain.copy()
    torque_strain = float(np.clip(1.0 - com_bal / 10.0, 0.0, 1.0))
    new_strain[0] = max(float(new_strain[0]), 0.85 * torque_strain)
    new_strain[17] = max(float(new_strain[17]), 0.72 * torque_strain)
    new_strain[20] = max(float(new_strain[20]), 0.68 * torque_strain)
    if landscape_side_hold:
        # Landscape cantilever hold puts extra counter-torque on thumb base & index knuckle
        new_strain[1] = max(float(new_strain[1]), 0.65 * torque_strain)
        new_strain[5] = max(float(new_strain[5]), 0.60 * torque_strain)

    return out_rgb, new_scores, new_strain, com_bal
