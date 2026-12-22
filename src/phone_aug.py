"""Pure NumPy/OpenCV synthetic handheld-smartphone occlusion + 3D perspective + hard-negative synthesizer (YOHO v0.4).

Upgrades over v0.3:
  1. 4 realistic device render styles:
     - Dark screen-off reflective glass with glare & punch-hole/Dynamic Island (38%)
     - Bright white / light-mode realistic App UI (status bar, header, cards, dark text bars) (32%)
     - Dark-mode colorful media/app UI (15%)
     - Matte / metallic smartphone back panel with camera island (15%)
  2. 3D perspective homography (`cv2.warpPerspective`) on 55% of phones to match oblique real-world camera angles.
  3. Supports BOTH portrait holds (65%) and landscape side-cantilever / bottom-tray holds (35%).
  4. `synthesize_hard_negative()` produces realistic non-hand negatives (empty phone on desk/blur,
     pure backgrounds, non-hand textures) for YOHO v0.4's native `hand_presence` rejection head.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from .ergonomics import (
    DeviceMechanicsSpec,
    combine_overall_comfort,
    compute_com_balance_score,
    evaluate_hand_ergonomics,
)


def _draw_rounded_rect_mask(h: int, w: int, radius: int) -> np.ndarray:
    r = max(1, min(radius, h // 2 - 1, w // 2 - 1))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def _create_phone_texture(ph: int, pw: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a realistic smartphone RGB + alpha texture across 4 wild-photo-grade visual styles."""
    short_side = min(ph, pw)
    radius = max(3, int(round(short_side * rng.uniform(0.11, 0.17))))
    alpha = _draw_rounded_rect_mask(ph, pw, radius)

    bezel_px = max(1.5, float(short_side * rng.uniform(0.025, 0.055)))
    dist_in = cv2.distanceTransform(alpha, cv2.DIST_L2, 5)
    inner_f = np.clip((dist_in - bezel_px) / 1.5, 0.0, 1.0)[..., None]

    bezel_palettes = [
        (32, 52, 86),    # midnight / dark blue
        (38, 40, 46),    # graphite
        (178, 182, 190), # silver / titanium
        (20, 20, 24),    # matte black
        (202, 194, 180), # warm starlight
        (230, 232, 236), # white bezel (older / bright phones)
    ]
    bezel_col = np.array(bezel_palettes[int(rng.integers(0, len(bezel_palettes)))], dtype=np.float32)

    style = float(rng.random())
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    yn = yy / max(1.0, ph - 1.0)
    xn = xx / max(1.0, pw - 1.0)

    if style < 0.38:
        # Style 1: Screen-off dark reflective glass with realistic specular reflection
        base = rng.uniform(8.0, 34.0, size=(1, 1, 3))
        glare_dir = float(rng.uniform(-1.0, 1.0))
        glare_phase = xn * glare_dir + yn * 0.45
        glare = np.exp(-((glare_phase - rng.uniform(-0.25, 0.85)) ** 2) / rng.uniform(0.04, 0.20))
        glare_strength = rng.uniform(14.0, 62.0)
        body = base + glare[..., None] * glare_strength
    elif style < 0.70:
        # Style 2: Bright white / light-mode realistic App UI (directly closes gap on daylight web/app photos!)
        bg_val = float(rng.uniform(225.0, 252.0))
        tint = rng.uniform(-8.0, 8.0, size=(1, 1, 3))
        body = np.full((ph, pw, 3), bg_val, dtype=np.float32) + tint

        # Colored top header / app bar (e.g., red/blue/green/white/dark)
        if float(rng.random()) < 0.72:
            hdr_h = max(4, int(ph * rng.uniform(0.08, 0.18)))
            accent_choices = [
                (220, 48, 42),   # media/news red
                (37, 99, 235),   # social/map blue
                (22, 163, 74),   # messaging green
                (24, 24, 30),    # dark header
                (245, 245, 248), # subtle light header
                (240, 140, 25),  # orange
            ]
            hdr_col = np.array(accent_choices[int(rng.integers(0, len(accent_choices)))], dtype=np.float32)
            body[:hdr_h, :] = hdr_col

        # UI cards, colorful thumbnails, and dark text line placeholders
        n_cards = int(rng.integers(2, 6))
        for _ in range(n_cards):
            y1 = int(rng.uniform(0.16, 0.76) * ph)
            y2 = min(ph - 2, y1 + int(rng.uniform(0.05, 0.16) * ph))
            x1 = int(rng.uniform(0.06, 0.22) * pw)
            x2 = min(pw - 2, int(rng.uniform(0.72, 0.94) * pw))
            if y2 > y1 and x2 > x1:
                if float(rng.random()) < 0.55:
                    # Colorful image/media card
                    card_col = rng.uniform(45.0, 230.0, size=(3,))
                    body[y1:y2, x1:x2] = 0.65 * card_col + 0.35 * body[y1:y2, x1:x2]
                else:
                    # Dark text bar lines
                    line_col = rng.uniform(30.0, 95.0, size=(3,))
                    body[y1:max(y1 + 2, y1 + (y2 - y1) // 3), x1:x2] = line_col

        # Subtle bottom navigation bar
        nav_y = max(2, int(ph * 0.88))
        body[nav_y:, :] = body[nav_y:, :] * 0.92
    elif style < 0.85:
        # Style 3: Dark-mode / colorful media App UI (e.g., music, maps, video player)
        c1 = rng.uniform(18.0, 58.0, size=(1, 1, 3))
        c2 = rng.uniform(25.0, 95.0, size=(1, 1, 3))
        body = c1 * (1.0 - yn[..., None]) + c2 * yn[..., None]
        for _ in range(int(rng.integers(2, 5))):
            y1 = int(rng.uniform(0.10, 0.75) * ph)
            y2 = min(ph - 2, y1 + int(rng.uniform(0.08, 0.22) * ph))
            x1 = int(rng.uniform(0.08, 0.24) * pw)
            x2 = min(pw - 2, int(rng.uniform(0.74, 0.92) * pw))
            if y2 > y1 and x2 > x1:
                card_col = rng.uniform(70.0, 245.0, size=(3,))
                body[y1:y2, x1:x2] = 0.6 * card_col + 0.4 * body[y1:y2, x1:x2]
    else:
        # Style 4: Matte / glass back panel with realistic camera bump
        base = rng.uniform(35.0, 225.0, size=(1, 1, 3))
        body = base + (0.5 - xn[..., None]) * rng.uniform(-22.0, 22.0)
        cam_w = max(5, int(short_side * rng.uniform(0.30, 0.40)))
        cam_h = max(5, int(short_side * rng.uniform(0.30, 0.42)))
        b_i = int(round(bezel_px))
        y1c, y2c = b_i + 2, min(ph - 2, b_i + 2 + cam_h)
        x1c, x2c = b_i + 2, min(pw - 2, b_i + 2 + cam_w)
        body[y1c:y2c, x1c:x2c] *= 0.62
        # Two small dark lens circles inside camera island
        lr = max(2, min(cam_w, cam_h) // 5)
        for dy_f in (0.30, 0.70):
            cy_l = int(y1c + (y2c - y1c) * dy_f)
            cx_l = int(x1c + (x2c - x1c) * 0.35)
            cv2.circle(body, (cx_l, cy_l), lr, (15.0, 15.0, 18.0), -1, cv2.LINE_AA)

    rgb = body * inner_f + bezel_col[None, None, :] * (1.0 - inner_f)
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return rgb, alpha


def _warp_phone_with_optional_perspective(
    phone_rgb: np.ndarray,
    phone_alpha: np.ndarray,
    center: np.ndarray,
    tilt_deg: float,
    out_w: int,
    out_h: int,
    rng: np.random.Generator,
    persp_prob: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp phone sprite onto canvas with optional 3D perspective foreshortening."""
    ph, pw = phone_rgb.shape[:2]
    src_pts = np.array(
        [[0.0, 0.0], [pw - 1.0, 0.0], [pw - 1.0, ph - 1.0], [0.0, ph - 1.0]],
        dtype=np.float32,
    )

    # Apply subtle 3D pitch/yaw foreshortening in phone-local frame before rotation
    local_pts = src_pts - np.array([[pw * 0.5, ph * 0.5]], dtype=np.float32)
    if float(rng.random()) < persp_prob:
        # Pitch (top vs bottom width) and yaw (left vs right height)
        pitch = float(rng.uniform(-0.14, 0.14))
        yaw = float(rng.uniform(-0.14, 0.14))
        skew_x = float(rng.uniform(-0.08, 0.08))
        # Top edge narrower/wider
        local_pts[0, 0] *= 1.0 - pitch
        local_pts[1, 0] *= 1.0 - pitch
        local_pts[2, 0] *= 1.0 + pitch
        local_pts[3, 0] *= 1.0 + pitch
        # Right edge shorter/taller
        local_pts[1, 1] *= 1.0 - yaw
        local_pts[2, 1] *= 1.0 - yaw
        local_pts[0, 1] *= 1.0 + yaw
        local_pts[3, 1] *= 1.0 + yaw
        # Mild shear
        local_pts[:, 0] += local_pts[:, 1] * skew_x

    # Rotate by tilt_deg and translate to center
    rad = math.radians(tilt_deg)
    c, s = math.cos(rad), math.sin(rad)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    dst_pts = (local_pts @ R.T) + center[None, :].astype(np.float32)

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_rgb = cv2.warpPerspective(phone_rgb, H, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    warped_alpha = cv2.warpPerspective(phone_alpha, H, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)
    return warped_rgb, warped_alpha


def _extract_real_bg_canvas(
    bg_img_rgb: np.ndarray,
    uv_px: Optional[np.ndarray],
    hand_mask: Optional[np.ndarray],
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """Extract a sharp, real-photo, hand-free and forearm-free natural scene canvas (zero mirror artifacts)."""
    h, w = bg_img_rgb.shape[:2]
    if hand_mask is not None and hand_mask.shape[:2] == (h, w):
        ys, xs = np.where(hand_mask > 15)
        if len(xs) > 10:
            pad = 14
            hx1 = max(0, int(xs.min()) - pad)
            hy1 = max(0, int(ys.min()) - pad)
            hx2 = min(w, int(xs.max()) + pad)
            hy2 = min(h, int(ys.max()) + pad)
        else:
            return None
    elif uv_px is not None and len(uv_px) > 0:
        pad = 24
        hx1 = max(0, int(np.floor(uv_px[:, 0].min())) - pad)
        hy1 = max(0, int(np.floor(uv_px[:, 1].min())) - pad)
        hx2 = min(w, int(np.ceil(uv_px[:, 0].max())) + pad)
        hy2 = min(h, int(np.ceil(uv_px[:, 1].max())) + pad)
    else:
        return None

    # Exclude forearm exit direction (from middle-MCP -> wrist out to image border) so zero forearm skin leaks
    blocked_side: Optional[str] = None
    if uv_px is not None and len(uv_px) >= 10:
        arm_dir = uv_px[0] - uv_px[9]
        if abs(float(arm_dir[1])) >= abs(float(arm_dir[0])):
            blocked_side = "bottom" if arm_dir[1] >= 0 else "top"
        else:
            blocked_side = "right" if arm_dir[0] >= 0 else "left"

    min_strip = max(40, int(min(h, w) * 0.18))
    candidates = []
    if blocked_side != "top" and hy1 >= min_strip:
        candidates.append(bg_img_rgb[0:hy1, 0:w])
    if blocked_side != "bottom" and (h - hy2) >= min_strip:
        candidates.append(bg_img_rgb[hy2:h, 0:w])
    if blocked_side != "left" and hx1 >= min_strip:
        candidates.append(bg_img_rgb[0:h, 0:hx1])
    if blocked_side != "right" and (w - hx2) >= min_strip:
        candidates.append(bg_img_rgb[0:h, hx2:w])

    if not candidates:
        return None

    # Weight by minimum side squared so we prefer tall/wide natural scenes over thin slivers
    weights = np.array([float(min(c.shape[0], c.shape[1])) ** 2 for c in candidates], dtype=np.float64)
    strip = candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))]
    sh, sw = strip.shape[:2]

    # Crop a natural square (or mild aspect <= 1.25) patch directly — ZERO mirror-tiling artifacts!
    side = min(sh, sw)
    crop_h = min(sh, int(round(side * float(rng.uniform(0.90, 1.20)))))
    crop_w = min(sw, int(round(side * float(rng.uniform(0.90, 1.20)))))
    y0 = int(rng.integers(0, max(1, sh - crop_h + 1)))
    x0 = int(rng.integers(0, max(1, sw - crop_w + 1)))
    patch = strip[y0:y0 + crop_h, x0:x0 + crop_w]

    if float(rng.random()) < 0.5:
        patch = patch[:, ::-1, :]
    if float(rng.random()) < 0.25:
        patch = np.rot90(patch, k=int(rng.choice([1, 3])))

    return cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)


def synthesize_hard_negative(
    bg_img_rgb: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    uv_px: Optional[np.ndarray] = None,
    hand_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Synthesize a realistic non-hand hard negative image (hand_presence = 0.0).

    Uses 72% SHARP natural photographic backgrounds extracted outside the hand/arm mask
    (preventing any blur-vs-sharp shortcut!), plus 28% studio gradients/geometric/blurred
    backdrops. 50% also composite a standalone 3D-perspective phone with NO hand.
    """
    if rng is None:
        rng = np.random.default_rng()
    h, w = bg_img_rgb.shape[:2]

    canvas: Optional[np.ndarray] = None
    bg_mode = float(rng.random())
    if bg_mode < 0.72:
        canvas = _extract_real_bg_canvas(bg_img_rgb, uv_px=uv_px, hand_mask=hand_mask, rng=rng)

    if canvas is None:
        sub_mode = float(rng.random())
        if sub_mode < 0.45:
            # Smooth studio / desk / wall gradient with fine sensor noise
            c1 = rng.uniform(15.0, 245.0, size=(1, 1, 3))
            c2 = np.clip(c1 + rng.uniform(-50.0, 50.0, size=(1, 1, 3)), 0.0, 255.0)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            t = (xx / max(1, w - 1)) * float(rng.uniform(0.0, 1.0)) + (yy / max(1, h - 1)) * float(rng.uniform(0.0, 1.0))
            t = np.clip(t, 0.0, 1.0)[..., None]
            noise = rng.normal(0.0, rng.uniform(1.5, 6.0), size=(h, w, 3))
            canvas = np.clip(c1 * (1.0 - t) + c2 * t + noise, 0.0, 255.0).astype(np.uint8)
        elif sub_mode < 0.78:
            # Crisp geometric indoor objects (books, laptop edge, desk lines, plates)
            c1 = rng.uniform(25.0, 225.0, size=(3,))
            canvas = np.full((h, w, 3), c1, dtype=np.uint8)
            for _ in range(int(rng.integers(3, 8))):
                x1, y1 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
                x2, y2 = int(rng.integers(x1 + 10, w)), int(rng.integers(y1 + 10, h))
                col = tuple(int(v) for v in rng.uniform(10, 245, size=(3,)))
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
            if float(rng.random()) < 0.4:
                canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
        else:
            # Out-of-focus bokeh background
            k = int(rng.choice([15, 25, 35]))
            base = cv2.GaussianBlur(bg_img_rgb, (k, k), sigmaX=float(k) * 0.4)
            qx = int(rng.integers(0, max(1, w // 2)))
            qy = int(rng.integers(0, max(1, h // 2)))
            cw = max(32, int(rng.uniform(0.4, 0.65) * w))
            ch = max(32, int(rng.uniform(0.4, 0.65) * h))
            canvas = cv2.resize(base[qy:min(h, qy + ch), qx:min(w, qx + cw)], (w, h), interpolation=cv2.INTER_LINEAR)

    # 50% of hard negatives place a standalone smartphone WITHOUT any hand!
    if float(rng.random()) < 0.50:
        is_land = float(rng.random()) < 0.45
        short_px = int(rng.uniform(0.20, 0.42) * min(w, h))
        long_px = int(np.clip(short_px * rng.uniform(1.85, 2.20), 50, int(max(w, h) * 0.78)))
        pw, ph = (long_px, short_px) if is_land else (short_px, long_px)
        phone_rgb, phone_alpha = _create_phone_texture(ph, pw, rng)
        center = np.array([rng.uniform(0.28, 0.72) * w, rng.uniform(0.28, 0.72) * h], dtype=np.float32)
        tilt = float(rng.uniform(-45.0, 45.0))
        w_rgb, w_alpha = _warp_phone_with_optional_perspective(phone_rgb, phone_alpha, center, tilt, w, h, rng)
        sh_mask = cv2.GaussianBlur(w_alpha, (15, 15), 5.0).astype(np.float32) / 255.0
        a3 = (w_alpha.astype(np.float32) / 255.0)[..., None]
        out = canvas.astype(np.float32) * (1.0 - 0.25 * sh_mask[..., None])
        out = w_rgb.astype(np.float32) * a3 + out * (1.0 - a3)
        canvas = np.clip(out, 0.0, 255.0).astype(np.uint8)

    return canvas


def apply_synthetic_phone_occlusion(
    img_rgb: np.ndarray,
    uv_px: np.ndarray,
    scores: np.ndarray,
    strain: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    landscape_prob: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Composite a realistic portrait or landscape smartphone (w/ optional 3D perspective) + exact CoM balance."""
    if rng is None:
        rng = np.random.default_rng()

    h, w = img_rgb.shape[:2]
    hand_min = uv_px.min(axis=0)
    hand_max = uv_px.max(axis=0)
    hand_span = max(float(hand_max[0] - hand_min[0]), float(hand_max[1] - hand_min[1]), 40.0)
    grip_center = np.mean(uv_px[[0, 2, 5, 9, 13, 17]], axis=0)

    is_landscape = float(rng.random()) < landscape_prob
    width_ratio = float(rng.uniform(0.62, 1.08))
    short_px = int(np.clip(round(hand_span * width_ratio * 0.78), 28, int(min(w, h) * 0.52)))
    aspect = float(rng.uniform(1.85, 2.25))
    long_px = int(np.clip(round(short_px * aspect), 56, int(max(w, h) * 0.80)))

    if not is_landscape:
        pw, ph = short_px, long_px
        r_bucket = float(rng.random())
        if r_bucket < 0.35:
            overhang = float(rng.uniform(-0.08, 0.14))
        elif r_bucket < 0.65:
            overhang = float(rng.uniform(0.14, 0.28))
        else:
            overhang = float(rng.uniform(0.28, 0.46))

        tilt_deg = float(rng.uniform(-22.0, 22.0))
        rad = math.radians(tilt_deg)
        axis_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)

        lateral_dir = uv_px[9] - uv_px[2]
        lat_unit = lateral_dir / (float(np.linalg.norm(lateral_dir)) + 1e-6)
        lat_shift = lat_unit * float(rng.uniform(0.05, 0.22)) * pw

        phone_center = grip_center + axis_vec * (overhang * ph) + lat_shift
        phone_center[0] = float(np.clip(phone_center[0], pw * 0.32, w - pw * 0.32))
        phone_center[1] = float(np.clip(phone_center[1], ph * 0.32, h - ph * 0.32))

        effective_overhang = float(np.dot(phone_center - grip_center, axis_vec)) / max(float(ph), 1.0)
        landscape_side_hold = False
    else:
        pw, ph = long_px, short_px
        tilt_deg = float(rng.uniform(-16.0, 16.0))
        rad = math.radians(tilt_deg)
        horiz_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)
        up_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)

        if float(rng.random()) < 0.65:
            landscape_side_hold = True
            finger_dir_x = float(np.mean(uv_px[[8, 12, 16], 0]) - uv_px[0, 0])
            sign = -1.0 if finger_dir_x < 0 else 1.0
            r_b = float(rng.random())
            if r_b < 0.25:
                lat_overhang = float(rng.uniform(0.02, 0.14))
            elif r_b < 0.60:
                lat_overhang = float(rng.uniform(0.16, 0.30))
            else:
                lat_overhang = float(rng.uniform(0.30, 0.44))

            vert_jitter = float(rng.uniform(-0.18, 0.18)) * ph
            phone_center = grip_center + horiz_vec * (sign * lat_overhang * pw) + up_vec * vert_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.32, w - pw * 0.32))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.32, h - ph * 0.32))
            effective_overhang = abs(float(np.dot(phone_center - grip_center, horiz_vec))) / max(float(pw), 1.0)
        else:
            landscape_side_hold = False
            vert_overhang = float(rng.uniform(0.22, 0.45))
            horiz_jitter = float(rng.uniform(-0.15, 0.15)) * pw
            phone_center = grip_center + up_vec * (vert_overhang * ph) + horiz_vec * horiz_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.32, w - pw * 0.32))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.32, h - ph * 0.32))
            effective_overhang = abs(float(np.dot(phone_center - grip_center, up_vec))) / max(float(ph), 1.0)
            width_ratio = max(width_ratio, float(rng.uniform(1.10, 1.45)))

    # Render phone & warp onto full image with 3D perspective diversity
    phone_rgb, phone_alpha = _create_phone_texture(ph, pw, rng)
    warped_rgb, warped_alpha = _warp_phone_with_optional_perspective(
        phone_rgb, phone_alpha, phone_center, tilt_deg, w, h, rng, persp_prob=0.55
    )

    # Soft cast shadow behind phone
    sh_dx = int(rng.integers(-10, 11))
    sh_dy = int(rng.integers(2, 12))
    M_sh = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
    shadow_mask = cv2.warpAffine(warped_alpha, M_sh, (w, h), borderValue=0)
    shadow_blur = cv2.GaussianBlur(shadow_mask, (15, 15), 5.0).astype(np.float32) / 255.0
    shadow_strength = float(rng.uniform(0.15, 0.38))

    canvas = img_rgb.astype(np.float32)
    canvas *= (1.0 - shadow_blur[..., None] * shadow_strength)

    # Foreground skin-wrap mask: thumb & wrapped fingertips sit in front of bezel/screen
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
        new_strain[1] = max(float(new_strain[1]), 0.65 * torque_strain)
        new_strain[5] = max(float(new_strain[5]), 0.60 * torque_strain)

    return out_rgb, new_scores, new_strain, com_bal


def apply_synthetic_phone_occlusion_v1(
    img_rgb: np.ndarray,
    uv_px: np.ndarray,
    xyz_norm: np.ndarray,
    scores: np.ndarray,
    muscle_mvc: np.ndarray,
    strain: np.ndarray,
    is_right: bool = True,
    rng: Optional[np.random.Generator] = None,
    landscape_prob: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, Optional[Tuple[float, float, float, float]]]:
    """v1.0 phone occlusion synthesizer returning `(rgb, scores, muscle_mvc, strain, com_bal, phone_bbox_px)`."""
    if rng is None:
        rng = np.random.default_rng()

    h, w = img_rgb.shape[:2]
    hand_min = uv_px.min(axis=0)
    hand_max = uv_px.max(axis=0)
    hand_span = max(float(hand_max[0] - hand_min[0]), float(hand_max[1] - hand_min[1]), 40.0)
    grip_center = np.mean(uv_px[[0, 2, 5, 9, 13, 17]], axis=0)

    is_landscape = float(rng.random()) < landscape_prob
    width_ratio = float(rng.uniform(0.62, 1.08))
    short_px = int(np.clip(round(hand_span * width_ratio * 0.78), 28, int(min(w, h) * 0.54)))
    aspect = float(rng.uniform(1.85, 2.25))
    long_px = int(np.clip(round(short_px * aspect), 56, int(max(w, h) * 0.84)))

    if not is_landscape:
        pw, ph = short_px, long_px
        r_bucket = float(rng.random())
        if r_bucket < 0.35:
            overhang = float(rng.uniform(-0.08, 0.14))
        elif r_bucket < 0.65:
            overhang = float(rng.uniform(0.14, 0.28))
        else:
            overhang = float(rng.uniform(0.28, 0.46))

        tilt_deg = float(rng.uniform(-22.0, 22.0))
        rad = math.radians(tilt_deg)
        axis_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)

        lateral_dir = uv_px[9] - uv_px[2]
        lat_unit = lateral_dir / (float(np.linalg.norm(lateral_dir)) + 1e-6)
        lat_shift = lat_unit * float(rng.uniform(0.05, 0.22)) * pw

        phone_center = grip_center + axis_vec * (overhang * ph) + lat_shift
        phone_center[0] = float(np.clip(phone_center[0], pw * 0.30, w - pw * 0.30))
        phone_center[1] = float(np.clip(phone_center[1], ph * 0.30, h - ph * 0.30))
        effective_overhang = float(np.dot(phone_center - grip_center, axis_vec)) / max(float(ph), 1.0)
        landscape_side_hold = False
    else:
        pw, ph = long_px, short_px
        tilt_deg = float(rng.uniform(-16.0, 16.0))
        rad = math.radians(tilt_deg)
        horiz_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)
        up_vec = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float32)

        if float(rng.random()) < 0.65:
            landscape_side_hold = True
            finger_dir_x = float(np.mean(uv_px[[8, 12, 16], 0]) - uv_px[0, 0])
            sign = -1.0 if finger_dir_x < 0 else 1.0
            r_b = float(rng.random())
            if r_b < 0.25:
                lat_overhang = float(rng.uniform(0.02, 0.14))
            elif r_b < 0.60:
                lat_overhang = float(rng.uniform(0.16, 0.30))
            else:
                lat_overhang = float(rng.uniform(0.30, 0.44))
            vert_jitter = float(rng.uniform(-0.18, 0.18)) * ph
            phone_center = grip_center + horiz_vec * (sign * lat_overhang * pw) + up_vec * vert_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.30, w - pw * 0.30))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.30, h - ph * 0.30))
            effective_overhang = abs(float(np.dot(phone_center - grip_center, horiz_vec))) / max(float(pw), 1.0)
        else:
            landscape_side_hold = False
            vert_overhang = float(rng.uniform(0.22, 0.45))
            horiz_jitter = float(rng.uniform(-0.15, 0.15)) * pw
            phone_center = grip_center + up_vec * (vert_overhang * ph) + horiz_vec * horiz_jitter
            phone_center[0] = float(np.clip(phone_center[0], pw * 0.30, w - pw * 0.30))
            phone_center[1] = float(np.clip(phone_center[1], ph * 0.30, h - ph * 0.30))
            effective_overhang = abs(float(np.dot(phone_center - grip_center, up_vec))) / max(float(ph), 1.0)
            width_ratio = max(width_ratio, float(rng.uniform(1.10, 1.45)))

    phone_rgb, phone_alpha = _create_phone_texture(ph, pw, rng)
    warped_rgb, warped_alpha = _warp_phone_with_optional_perspective(
        phone_rgb, phone_alpha, phone_center, tilt_deg, w, h, rng, persp_prob=0.55
    )

    ys, xs = np.where(warped_alpha > 20)
    phone_bbox: Optional[Tuple[float, float, float, float]] = None
    if len(xs) >= 16:
        phone_bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    sh_dx = int(rng.integers(-10, 11))
    sh_dy = int(rng.integers(2, 12))
    M_sh = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
    shadow_mask = cv2.warpAffine(warped_alpha, M_sh, (w, h), borderValue=0)
    shadow_blur = cv2.GaussianBlur(shadow_mask, (15, 15), 5.0).astype(np.float32) / 255.0
    shadow_strength = float(rng.uniform(0.15, 0.38))

    canvas = img_rgb.astype(np.float32) * (1.0 - shadow_blur[..., None] * shadow_strength)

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

    thumb_pairs = [(2, 3), (3, 4)] if landscape_side_hold else [(3, 4)]
    for a, b in thumb_pairs:
        pa = (int(round(uv_px[a, 0])), int(round(uv_px[a, 1])))
        pb = (int(round(uv_px[b, 0])), int(round(uv_px[b, 1])))
        cv2.line(fg_mask, pa, pb, 255, max(3, int(tip_radius * 1.5)), cv2.LINE_AA)

    fg_soft = cv2.GaussianBlur(fg_mask, (5, 5), 1.2).astype(np.float32) / 255.0
    eff_alpha = (warped_alpha.astype(np.float32) / 255.0) * (1.0 - 0.90 * fg_soft)
    eff_a3 = eff_alpha[..., None]
    out_rgb = np.clip(warped_rgb.astype(np.float32) * eff_a3 + canvas * (1.0 - eff_a3), 0.0, 255.0).astype(np.uint8)

    ev = evaluate_hand_ergonomics(
        xyz_norm,
        handedness="right" if is_right else "left",
        device_spec=DeviceMechanicsSpec(
            mass_g=200.0,
            overhang_ratio=effective_overhang,
            width_ratio=width_ratio,
            aspect_ratio=aspect,
            is_landscape=is_landscape,
        ),
    )
    return out_rgb, ev.as_score_vector(), ev.muscle_group_mvc.copy(), ev.joint_strain.copy(), float(ev.com_balance), phone_bbox
