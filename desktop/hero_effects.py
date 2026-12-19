"""Original superhero / supervillain effects, drawn live on top of the face
and body found by the AI models in ai_effects.py.

The masks are drawn procedurally (no image assets) as an upright "template"
in face coordinates, then warped onto the detected face every frame, so they
turn and scale with your head.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

# Template coordinate system: 400 x 500, eyes at (130,200) / (270,200),
# mouth centre at (200,350). These are matched to the detected landmarks.
TW, TH = 400, 500
TPL_PTS = np.float32([[130, 200], [270, 200], [200, 350]])


# --------------------------------------------------------------------------
# Face tracking helpers
# --------------------------------------------------------------------------

class FaceSmoother:
    """Smooths landmark jitter so masks don't shake."""

    def __init__(self) -> None:
        self.prev: np.ndarray | None = None

    def points(self, f: np.ndarray) -> np.ndarray:
        reye = (f[4], f[5])
        leye = (f[6], f[7])
        mouth = ((f[10] + f[12]) / 2, (f[11] + f[13]) / 2)
        pts = np.float32([reye, leye, mouth])
        if self.prev is not None:
            jump = float(np.abs(pts - self.prev).max())
            eye_d = max(1.0, float(np.linalg.norm(pts[1] - pts[0])))
            # steady when still (hides jitter), instant when you really move
            if jump < eye_d * 0.03:
                w = 0.6
            elif jump < eye_d * 0.08:
                w = 0.3
            else:
                w = 0.0
            pts = self.prev * w + pts * (1.0 - w)
        self.prev = pts
        return pts


def _transform(pts: np.ndarray, src_pts: np.ndarray = TPL_PTS) -> np.ndarray | None:
    m, _ = cv2.estimateAffinePartial2D(src_pts, pts)
    return m


def _overlay(img: np.ndarray, tpl: np.ndarray, alpha: np.ndarray, m: np.ndarray,
             glow: np.ndarray | None = None) -> None:
    """Warp a BGR template + alpha (float32 0..1) onto img in place.
    `glow` (BGR) is added on top, for glowing eyes etc."""
    h, w = img.shape[:2]
    th, tw = tpl.shape[:2]
    corners = cv2.transform(np.float32([[[0, 0], [tw, 0], [tw, th], [0, th]]]), m)[0]
    x0, y0 = np.floor(corners.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 2
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    m2 = m.copy()
    m2[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    fg = cv2.warpAffine(tpl, m2, size, flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(alpha, m2, size, flags=cv2.INTER_LINEAR)
    roi = img[y0:y1, x0:x1]
    out = cv2.blendLinear(fg, roi, a, 1.0 - a)
    if glow is not None:
        out = cv2.add(out, cv2.warpAffine(glow, m2, size, flags=cv2.INTER_LINEAR))
    img[y0:y1, x0:x1] = out


def _mirror(poly):
    """Mirror template points across the face's vertical centre line."""
    return [(TW - x, y) for (x, y) in poly]


# --------------------------------------------------------------------------
# Templates (built once)
# --------------------------------------------------------------------------

def _metal(h: int, w: int, tint=(1.0, 1.0, 1.05), seed: int = 1) -> np.ndarray:
    """Brushed steel with cylindrical shading."""
    xs = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    shade = 0.35 + 0.65 * np.clip(np.cos(xs * np.pi / 2), 0, 1) ** 0.7
    shade = shade * (1.0 - 0.25 * ys)
    rng = np.random.default_rng(seed)
    brushed = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=12, sigmaY=0.6)
    base = np.clip(shade * 185 + brushed * 18, 0, 255)
    return np.clip(np.stack([base * tint[0], base * tint[1], base * tint[2]], axis=-1), 0, 255).astype(np.uint8)


def _build_iron_mask():
    face = [(52, 85), (100, 22), (200, 4), (300, 22), (348, 85), (374, 200), (362, 305),
            (325, 405), (262, 478), (200, 496), (138, 478), (75, 405), (38, 305), (26, 200)]
    alpha = np.zeros((TH, TW), np.uint8)
    cv2.fillPoly(alpha, [np.int32(face)], 255, cv2.LINE_AA)
    tpl = _metal(TH, TW)

    dark, edge, light = (28, 28, 30), (70, 70, 75), (235, 235, 240)
    # brow ridge
    cv2.polylines(tpl, [np.int32([(40, 170), (130, 150), (200, 160), (270, 150), (360, 170)])], False, edge, 10, cv2.LINE_AA)
    cv2.polylines(tpl, [np.int32([(40, 163), (130, 143), (200, 153), (270, 143), (360, 163)])], False, light, 2, cv2.LINE_AA)
    # forehead plate seam
    cv2.polylines(tpl, [np.int32([(95, 95), (200, 70), (305, 95)])], False, edge, 4, cv2.LINE_AA)
    # eye slits
    slit = [(78, 198), (110, 183), (160, 186), (185, 200), (160, 212), (110, 214)]
    for poly in (slit, _mirror(slit)):
        cv2.fillPoly(tpl, [np.int32(poly)], dark, cv2.LINE_AA)
    # nose ridge
    cv2.line(tpl, (200, 165), (200, 305), light, 5, cv2.LINE_AA)
    cv2.line(tpl, (207, 170), (207, 305), edge, 3, cv2.LINE_AA)
    # cheek plate seams
    seam = [(165, 300), (110, 335), (80, 400)]
    for poly in (seam, _mirror(seam)):
        cv2.polylines(tpl, [np.int32(poly)], False, edge, 4, cv2.LINE_AA)
    # mouth grille
    cv2.rectangle(tpl, (145, 342), (255, 378), dark, -1, cv2.LINE_AA)
    for x in range(152, 252, 13):
        cv2.line(tpl, (x, 344), (x, 376), (95, 95, 100), 4, cv2.LINE_AA)
    # rivets
    for (cx, cy) in [(72, 250), (328, 250), (110, 350), (290, 350), (200, 40), (150, 455), (250, 455),
                     (90, 120), (310, 120)]:
        cv2.circle(tpl, (cx, cy), 7, edge, -1, cv2.LINE_AA)
        cv2.circle(tpl, (cx - 2, cy - 2), 3, light, -1, cv2.LINE_AA)
    # outer rim
    cv2.polylines(tpl, [np.int32(face)], True, edge, 7, cv2.LINE_AA)

    glow = np.zeros((TH, TW, 3), np.uint8)
    for poly in (slit, _mirror(slit)):
        cv2.fillPoly(glow, [np.int32(poly)], (40, 60, 255), cv2.LINE_AA)
    glow = cv2.add(cv2.GaussianBlur(glow, (0, 0), 9), cv2.GaussianBlur(glow, (0, 0), 3))
    return tpl, alpha.astype(np.float32) / 255.0, glow


def _build_hero_mask():
    shape = [(48, 175), (85, 150), (140, 148), (200, 168), (260, 148), (315, 150), (352, 175),
             (345, 225), (300, 252), (240, 245), (200, 228), (160, 245), (100, 252), (55, 225)]
    alpha = np.zeros((TH, TW), np.uint8)
    cv2.fillPoly(alpha, [np.int32(shape)], 255, cv2.LINE_AA)
    for cx in (130, 270):
        cv2.ellipse(alpha, (cx, 202), (38, 24), 0, 0, 360, 0, -1, cv2.LINE_AA)
    ys = np.linspace(0, 1, TH, dtype=np.float32)[:, None, None]
    tpl = np.zeros((TH, TW, 3), np.float32) + np.float32([40, 30, 200])   # deep red
    tpl = np.clip(tpl * (1.25 - 0.6 * ys), 0, 255).astype(np.uint8)
    cv2.polylines(tpl, [np.int32(shape)], True, (20, 10, 110), 4, cv2.LINE_AA)
    for cx in (130, 270):
        cv2.ellipse(tpl, (cx, 202), (40, 26), 0, 0, 360, (240, 240, 255), 3, cv2.LINE_AA)
    cv2.line(tpl, (95, 165), (160, 160), (120, 120, 255), 3, cv2.LINE_AA)    # highlight
    return tpl, alpha.astype(np.float32) / 255.0


def _build_visor():
    alpha = np.zeros((TH, TW), np.uint8)
    cv2.rectangle(alpha, (60, 168), (340, 236), 255, -1, cv2.LINE_AA)
    cv2.circle(alpha, (60, 202), 34, 255, -1, cv2.LINE_AA)
    cv2.circle(alpha, (340, 202), 34, 255, -1, cv2.LINE_AA)
    a = alpha.astype(np.float32) / 255.0 * 0.82
    xs = np.linspace(-1, 1, TW, dtype=np.float32)[None, :]
    base = np.zeros((TH, TW, 3), np.float32)
    base[:] = (255, 230, 40)                                   # cyan (BGR)
    base *= (0.55 + 0.45 * (1 - np.abs(xs)))[:, :, None]
    tpl = base.astype(np.uint8)
    cv2.rectangle(tpl, (60, 168), (340, 236), (255, 255, 200), 3, cv2.LINE_AA)
    glow = np.zeros((TH, TW, 3), np.uint8)
    cv2.rectangle(glow, (40, 160), (360, 244), (255, 200, 0), 6, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 10)
    return tpl, a, glow


_CACHE: dict = {}


def _tpl(name: str):
    if name not in _CACHE:
        _CACHE[name] = {"iron": _build_iron_mask, "hero": _build_hero_mask, "visor": _build_visor}[name]()
    return _CACHE[name]


# --------------------------------------------------------------------------
# Effects
# --------------------------------------------------------------------------

def iron_mask(img: np.ndarray, pts: np.ndarray) -> None:
    m = _transform(pts)
    if m is None:
        return
    tpl, alpha, glow = _tpl("iron")
    flicker = 0.85 + 0.15 * math.sin(time.monotonic() * 9)
    _overlay(img, tpl, alpha, m, cv2.multiply(glow, (flicker, flicker, flicker, 0)))


def hero_mask(img: np.ndarray, pts: np.ndarray) -> None:
    m = _transform(pts)
    if m is None:
        return
    tpl, alpha = _tpl("hero")
    _overlay(img, tpl, alpha, m)


def cyber_visor(img: np.ndarray, pts: np.ndarray) -> None:
    m = _transform(pts)
    if m is None:
        return
    tpl, alpha, glow = _tpl("visor")
    t = time.monotonic()
    frame_tpl = tpl.copy()
    x = int(70 + (math.sin(t * 2.2) * 0.5 + 0.5) * 260)       # scanning bar
    cv2.line(frame_tpl, (x, 172), (x, 232), (255, 255, 255), 6, cv2.LINE_AA)
    for i in range(4):                                          # HUD ticks
        yy = 180 + i * 14
        cv2.line(frame_tpl, (85, yy), (85 + int(30 + 25 * math.sin(t * 3 + i)), yy), (120, 60, 0), 2)
    _overlay(img, frame_tpl, alpha, m, glow)
    # HUD text next to the head
    eye_d = float(np.linalg.norm(pts[1] - pts[0]))
    tx, ty = int(pts[1][0] + eye_d * 1.4), int(pts[1][1] - eye_d * 0.6)
    scale = max(0.4, eye_d / 120)
    for i, text in enumerate(("TARGET LOCKED", f"PWR {int(80 + 20 * math.sin(t))}%", "SCANNING...")):
        org = (tx, ty + int(i * 32 * scale))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 230, 60), 1, cv2.LINE_AA)


def laser_eyes(img: np.ndarray, pts: np.ndarray) -> None:
    h, w = img.shape[:2]
    eye_d = float(np.linalg.norm(pts[1] - pts[0]))
    ang = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
    s = 0.5                                                     # glow drawn at half size
    canvas = np.zeros((int(h * s), int(w * s), 3), np.uint8)
    t = time.monotonic()
    pulse = 0.8 + 0.2 * math.sin(t * 12)
    for (ex, ey) in pts[:2]:
        c = (int(ex * s), int(ey * s))
        r = max(2, int(eye_d * 0.22 * s * pulse))
        cv2.circle(canvas, c, r * 2, (0, 0, 200), -1, cv2.LINE_AA)
        cv2.circle(canvas, c, r, (90, 90, 255), -1, cv2.LINE_AA)
        # lens-flare streaks
        for k, (da, ln) in enumerate(((0.0, 3.2), (math.pi / 2, 0.9), (0.35, 1.3), (-0.35, 1.3))):
            L = eye_d * ln * s * pulse
            dx, dy = math.cos(ang + da) * L, math.sin(ang + da) * L
            cv2.line(canvas, (int(c[0] - dx), int(c[1] - dy)), (int(c[0] + dx), int(c[1] + dy)),
                     (40, 40, 255), max(1, int(eye_d * 0.03 * s)), cv2.LINE_AA)
    glow = cv2.GaussianBlur(canvas, (0, 0), max(2.0, eye_d * 0.12 * s))
    layer = cv2.resize(cv2.add(cv2.add(glow, glow), canvas), (w, h), interpolation=cv2.INTER_LINEAR)
    img[:] = cv2.add(img, layer)
    for (ex, ey) in pts[:2]:                                    # white-hot core
        cv2.circle(img, (int(ex), int(ey)), max(2, int(eye_d * 0.07)), (230, 240, 255), -1, cv2.LINE_AA)


def power_aura(img: np.ndarray, mask: np.ndarray, color=(255, 170, 60), darken: float = 0.35,
               exclude=None) -> np.ndarray:
    """Lightning crackling around the body. `mask` is the soft person mask (0..1).
    `exclude` = outline points (N x 2, image pixels): no aura on that shape
    (e.g. the hand shooting Zeus bolts)."""
    h, w = img.shape[:2]
    s = 4
    small = (cv2.resize(mask, (w // s, h // s)) > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hand_m = None
    if exclude is not None and len(exclude) >= 3:
        hand_m = np.zeros_like(small)
        cv2.fillConvexPoly(hand_m, np.round(np.asarray(exclude) / s).astype(np.int32), 1)
        hand_m = cv2.dilate(hand_m, np.ones((5, 5), np.uint8))   # a little margin around the fingers
    m = mask if mask.dtype == np.float32 else mask.astype(np.float32)
    bg = cv2.add(cv2.multiply(img, (darken, darken, darken, 0)),
                 (color[0] * 0.12, color[1] * 0.12, color[2] * 0.12, 0))
    out = cv2.blendLinear(img, bg, m, 1.0 - m)
    if not contours:
        return out
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) * s
    if len(cnt) < 10:
        return out
    centre = cnt.mean(axis=0)
    rng = np.random.default_rng()
    bolts = np.zeros((h // 2, w // 2, 3), np.uint8)
    if hand_m is not None:
        ix = np.clip((cnt[:, 0] / s).astype(int), 0, hand_m.shape[1] - 1)
        iy = np.clip((cnt[:, 1] / s).astype(int), 0, hand_m.shape[0] - 1)
        cnt = cnt[hand_m[iy, ix] == 0]                          # no bolts out of the Zeus hand
        if len(cnt) < 10:
            return out
    for idx in rng.choice(len(cnt), size=min(14, len(cnt)), replace=False):
        p = cnt[idx]
        d = p - centre
        d /= max(1e-3, float(np.linalg.norm(d)))
        pts = [p]
        step = w * 0.025
        for _ in range(int(rng.integers(3, 7))):
            jitter = rng.normal(0, 1, 2) * step * 0.9
            pts.append(pts[-1] + d * step + jitter)
        poly = (np.array(pts) / 2).astype(np.int32)
        cv2.polylines(bolts, [poly], False, color, 3, cv2.LINE_AA)
        cv2.polylines(bolts, [poly], False, (255, 255, 255), 1, cv2.LINE_AA)
    # glowing body outline
    edge = cv2.morphologyEx(small * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if hand_m is not None:
        edge[hand_m > 0] = 0                                    # no glow rim on the Zeus hand
    edge = cv2.resize(edge, (w // 2, h // 2))
    rim = cv2.merge([cv2.multiply(edge, c / 255.0) for c in color])
    q = cv2.resize(cv2.add(bolts, rim), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(q, (0, 0), w / 400), (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
    layer = cv2.add(cv2.add(glow, glow), bolts)
    return cv2.add(out, cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR))


# --------------------------------------------------------------------------
# Custom mask from the user's own PNG
# --------------------------------------------------------------------------

class CustomMask:
    """Puts the user's own PNG (with transparency) on the face.

    The PNG should show a mask / helmet seen from the front. Its visible area
    is fitted so the eyes sit at ~42% of its height and ~1/3 and 2/3 of its
    width; `scale` and `up` fine-tune the fit (also live with hotkeys).
    """

    MAX_SIDE = 600

    def __init__(self, path: str, scale: float = 1.0, up: float = 0.0) -> None:
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"cannot read image '{path}'")
        if raw.ndim == 2:
            raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
        self.warning = None
        if raw.shape[2] == 3:
            # No transparency: treat (near-)white background as transparent.
            alpha = np.where(raw.min(axis=2) > 235, 0, 255).astype(np.uint8)
            raw = np.dstack([raw, alpha])
            self.warning = "the image has no transparency, so white is treated as see-through (use a PNG with a transparent background for best results)"
        if raw.dtype != np.uint8:  # 16-bit PNG
            raw = (raw / 257).astype(np.uint8)
        ys, xs = np.nonzero(raw[:, :, 3] > 10)
        if len(xs) == 0:
            raise ValueError(f"image '{path}' is completely transparent")
        raw = raw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]        # crop to visible part
        h, w = raw.shape[:2]
        k = min(1.0, self.MAX_SIDE / max(h, w))
        if k < 1.0:
            raw = cv2.resize(raw, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        self.bgr = np.ascontiguousarray(raw[:, :, :3])
        self.alpha = raw[:, :, 3].astype(np.float32) / 255.0
        self.scale = scale
        self.up = up

    def adjust(self, scale: float = 0.0, up: float = 0.0) -> str:
        self.scale = round(min(3.0, max(0.3, self.scale + scale)), 2)
        self.up = round(min(1.5, max(-1.5, self.up + up)), 2)
        return f"custom mask size {self.scale:.2f}x, height {self.up:+.2f}"

    def _src_points(self) -> np.ndarray:
        h, w = self.bgr.shape[:2]
        pts = np.float32([[w / 3, h * 0.42], [w * 2 / 3, h * 0.42], [w / 2, h * 0.42 + w / 3 * 1.07]])
        c = pts[:2].mean(axis=0)
        pts = c + (pts - c) / self.scale
        eye_d = float(pts[1][0] - pts[0][0])
        pts[:, 1] += self.up * eye_d          # moving the anchors down lifts the mask
        return pts

    def draw(self, img: np.ndarray, pts: np.ndarray) -> None:
        m = _transform(pts, self._src_points())
        if m is not None:
            _overlay(img, self.bgr, self.alpha, m)


# --------------------------------------------------------------------------
# Hooded cloak (stand-alone effect)
# --------------------------------------------------------------------------

CLOAK_COLORS = {                       # BGR base colours
    "green": (40, 105, 28),
    "white": (225, 225, 225),
    "gold": (40, 150, 200),
    "black": (30, 28, 28),
    "purple": (95, 30, 75),
    "red": (30, 25, 120),
    "blue": (110, 50, 25),
}

# Hood template: 800 x 900, eyes at (330,400) / (470,400), mouth at (400,550)
HW, HH = 800, 900
HOOD_PTS = np.float32([[330, 400], [470, 400], [400, 550]])


def _fabric(h: int, w: int, color, seed: int = 3) -> np.ndarray:
    """Cloth texture: base colour with soft vertical folds."""
    rng = np.random.default_rng(seed)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    folds = np.zeros((h, w), np.float32)
    for _ in range(7):
        f = rng.uniform(0.008, 0.03)
        ph = rng.uniform(0, 6.28)
        sway = rng.uniform(5, 25)
        folds += np.sin(xs * f + ph + np.sin(ys * 0.01 + ph) * sway * 0.05)
    folds = 0.82 + 0.12 * (folds / 7)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) * 0.04
    shade = np.clip(folds + grain, 0.4, 1.2)
    base = np.float32(color)[None, None, :] * 1.6
    return np.clip(base * shade[:, :, None], 0, 255).astype(np.uint8)


def _build_hood(color):
    left = [(400, 48), (318, 60), (250, 102), (202, 170), (172, 262), (160, 375), (162, 495),
            (150, 600), (118, 690), (66, 775), (24, 860), (10, 900)]
    outer = left + [(HW - x, y) for (x, y) in reversed(left)]
    hood = np.zeros((HH, HW), np.uint8)
    cv2.fillPoly(hood, [np.int32(outer)], 255, cv2.LINE_AA)
    opening = np.zeros((HH, HW), np.uint8)
    cv2.ellipse(opening, (400, 432), (168, 230), 0, 0, 360, 255, -1, cv2.LINE_AA)
    hood = cv2.subtract(hood, opening)

    yy, xx = np.mgrid[0:HH, 0:HW].astype(np.float32)
    r = np.sqrt(((xx - 400) / 168) ** 2 + ((yy - 432) / 230) ** 2)
    # volume: darker at the outer edge and deep inside next to the face
    dt = cv2.distanceTransform((hood > 0).astype(np.uint8), cv2.DIST_L2, 5)
    edge = 0.55 + 0.45 * np.clip(dt / 45.0, 0, 1)
    inner = np.clip(0.6 + (r - 1.0) * 1.4, 0.6, 1.0)
    top_light = 1.0 + 0.12 * np.clip((430 - yy) / 380, 0, 1)
    shade = 0.62 * edge * inner * top_light
    fabric = _fabric(HH, HW, color).astype(np.float32)
    tpl = np.clip(fabric * shade[:, :, None], 0, 255).astype(np.uint8)
    # subtle seam along the top of the hood
    cv2.line(tpl, (400, 52), (400, 196), tuple(int(c * 0.6) for c in color), 3, cv2.LINE_AA)

    alpha = hood.astype(np.float32) / 255.0
    alpha *= np.clip((880 - yy) / 200.0, 0, 1)          # melt into the body cloak
    # shadow the hood casts on the face (strongest at the top)
    inside = r < 1.0
    top = np.where(yy < 432, 1.0, 0.4)
    shadow = (np.clip((r - 0.6) / 0.4, 0, 1) ** 1.6 * 0.85 * top * inside).astype(np.float32)
    tpl[inside & (hood == 0)] = (6, 8, 6)
    alpha = np.maximum(alpha, shadow)
    return tpl, cv2.GaussianBlur(alpha, (3, 3), 0)


class HoodedCloak:
    """A cloth cloak over the body (AI person mask) plus a hood over the head
    (AI face landmarks)."""

    def __init__(self, color: str = "green") -> None:
        self.set_color(color)
        self._fabric_cache: tuple | None = None

    def set_color(self, color: str) -> None:
        self.color_name = color if color in CLOAK_COLORS else "green"
        self.color = CLOAK_COLORS[self.color_name]
        self.hood_tpl, self.hood_alpha = _build_hood(self.color)
        self._fabric_cache = None

    def fabric_for(self, w: int, h: int) -> np.ndarray:
        if self._fabric_cache is None or self._fabric_cache[0] != (w, h):
            self._fabric_cache = ((w, h), _fabric(h, w, self.color, seed=5))
        return self._fabric_cache[1]

    def next_color(self) -> str:
        names = list(CLOAK_COLORS)
        self.set_color(names[(names.index(self.color_name) + 1) % len(names)])
        return self.color_name

    def draw(self, img: np.ndarray, mask: np.ndarray, pts: np.ndarray | None) -> np.ndarray:
        h, w = img.shape[:2]
        if pts is None:
            return img
        eye_mid = (pts[0] + pts[1]) / 2
        eye_d = float(np.linalg.norm(pts[1] - pts[0]))
        chin_y = float(pts[2][1] + (pts[2][1] - eye_mid[1]) * 0.6)

        # body: recolour the person below the chin as cloth, keeping the
        # original light and folds so it looks worn, not pasted on
        if self._fabric_cache is None or self._fabric_cache[0] != (w, h):
            self._fabric_cache = ((w, h), _fabric(h, w, self.color, seed=5))
        fabric = self._fabric_cache[1]
        small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        lum = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 2)
        lum = cv2.convertScaleAbs(lum, alpha=0.55, beta=115)      # 0.45 .. 1.0 of 255
        lum = cv2.resize(lum, (w, h), interpolation=cv2.INTER_LINEAR)
        cloth = cv2.multiply(fabric, cv2.merge([lum, lum, lum]), scale=1 / 255.0)

        ramp = np.clip((np.arange(h, dtype=np.float32) - chin_y) / max(1.0, eye_d * 0.35), 0, 1)
        firm = np.clip((mask - 0.25) * 1.8, 0, 1)            # crisper body edge
        body = (firm * ramp[:, None]).astype(np.float32)
        out = cv2.blendLinear(cloth, img, body, 1.0 - body)

        return self.draw_hood(out, pts)

    def draw_hood(self, img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        m = _transform(pts, HOOD_PTS)
        if m is not None:
            _overlay(img, self.hood_tpl, self.hood_alpha, m)
        return img


# --------------------------------------------------------------------------
# 3D face-mesh versions (used when the face mesh model is available)
# --------------------------------------------------------------------------

def _build_shades_template():
    """Sunglasses drawn on a transparent template, so they can be wrapped
    onto the face mesh."""
    from ai_effects import _draw_shades   # (imported here: avoids a circular import)
    key = (255, 0, 255)
    canvas = np.full((TH, TW, 3), key, np.uint8)
    _draw_shades(canvas, (130.0, 200.0), (270.0, 200.0), 140.0)
    alpha = (np.any(canvas != np.uint8(key), axis=2)).astype(np.uint8) * 255
    alpha = cv2.erode(alpha, np.ones((2, 2), np.uint8))
    canvas[alpha == 0] = 0
    return canvas, cv2.GaussianBlur(alpha, (3, 3), 0).astype(np.float32) / 255.0


class FireBreath:
    """Fire that pours out of your mouth while it is open."""

    def __init__(self) -> None:
        self.parts = np.zeros((0, 6), np.float32)    # x, y, vx, vy, life, size
        self.rng = np.random.default_rng()
        self.last = None

    def draw(self, img: np.ndarray, mouth: np.ndarray, down: np.ndarray, face_h: float, opening: float) -> None:
        import time as _t
        now = _t.monotonic()
        dt = 1 / 30 if self.last is None else min(0.1, now - self.last)
        self.last = now
        power = min(1.0, (opening - 0.09) / 0.12)              # a smile (~0.06) is not enough
        if power > 0:                                            # mouth really open: spawn
            n = int(8 + power * 40)
            spread = self.rng.normal(0, 0.25 + 0.15 * power, n)
            speed = face_h * (2.2 + self.rng.random(n) * 1.6) * (0.6 + power)
            ang = math.atan2(down[1], down[0]) + spread
            new = np.zeros((n, 6), np.float32)
            new[:, 0] = mouth[0] + self.rng.normal(0, face_h * 0.03, n)
            new[:, 1] = mouth[1]
            new[:, 2] = np.cos(ang) * speed
            new[:, 3] = np.sin(ang) * speed
            new[:, 4] = 1.0
            new[:, 5] = face_h * (0.05 + self.rng.random(n) * 0.06)
            self.parts = np.concatenate([self.parts, new])[-900:]
        if len(self.parts) == 0:
            return
        p = self.parts
        p[:, 0] += p[:, 2] * dt
        p[:, 1] += p[:, 3] * dt
        p[:, 3] -= face_h * 1.2 * dt                              # flames rise
        p[:, 4] -= dt * 1.6
        p[:, 5] *= 1.0 + dt * 2.5
        self.parts = p[p[:, 4] > 0]
        h, w = img.shape[:2]
        s = 0.5
        canvas = np.zeros((int(h * s), int(w * s), 3), np.uint8)
        for x, y, _, _, life, size in self.parts:
            # white-yellow when fresh, orange then red as it dies
            col = (int(40 * life), int(80 + 170 * life ** 1.5), 255)
            cv2.circle(canvas, (int(x * s), int(y * s)), max(1, int(size * s * (0.5 + life * 0.5))), col, -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(canvas, (0, 0), max(2.0, face_h * s * 0.06))
        layer = cv2.resize(cv2.add(canvas, cv2.add(glow, glow)), (w, h), interpolation=cv2.INTER_LINEAR)
        img[:] = cv2.add(img, layer)


class MeshEffects:
    """Face effects drawn on the 3D face mesh (they bend with your face)."""

    def __init__(self) -> None:
        self._r: dict = {}
        self.fire = FireBreath()

    def _renderer(self, key, make):
        if key not in self._r:
            self._r[key] = make()
        return self._r[key]

    def draw(self, style: str, img: np.ndarray, lm: np.ndarray, custom=None, cloak=None) -> None:
        import face_mesh as fm
        if style == "iron-mask":
            tpl, alpha, glow = _tpl("iron")
            r = self._renderer("iron", lambda: fm.MeshRenderer(tpl, alpha, TPL_PTS, rings=(1.25,), glow=glow))
            flicker = 0.85 + 0.15 * math.sin(time.monotonic() * 9)
            r.glow = cv2.multiply(glow, (flicker, flicker, flicker, 0))
            r.render(img, lm)
        elif style == "hero-mask":
            tpl, alpha = _tpl("hero")
            self._renderer("hero", lambda: fm.MeshRenderer(tpl, alpha, TPL_PTS, rings=(1.25,))).render(img, lm)
        elif style == "shades":
            r = self._renderer("shades", lambda: fm.MeshRenderer(*_build_shades_template(), TPL_PTS, rings=(1.25,)))
            r.render(img, lm)
        elif style == "cyber-visor":
            tpl, alpha, glow = _tpl("visor")
            r = self._renderer("visor", lambda: fm.MeshRenderer(tpl, alpha, TPL_PTS, rings=(1.25,), glow=glow))
            t = time.monotonic()
            frame_tpl = tpl.copy()
            x = int(70 + (math.sin(t * 2.2) * 0.5 + 0.5) * 260)
            cv2.line(frame_tpl, (x, 172), (x, 232), (255, 255, 255), 6, cv2.LINE_AA)
            r.render(img, lm, tpl=frame_tpl)
            pts = fm.anchor_points(lm)
            eye_d = float(np.linalg.norm(pts[1] - pts[0]))
            tx, ty = int(pts[1][0] + eye_d * 1.4), int(pts[1][1] - eye_d * 0.6)
            scale = max(0.4, eye_d / 120)
            for i, text in enumerate(("TARGET LOCKED", f"PWR {int(80 + 20 * math.sin(t))}%", "SCANNING...")):
                org = (tx, ty + int(i * 32 * scale))
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 230, 60), 1, cv2.LINE_AA)
        elif style == "laser-eyes":
            laser_eyes(img, fm.anchor_points(lm, iris=True))
        elif style == "custom-mask" and custom is not None:
            key = ("custom", id(custom), custom.scale, custom.up)
            r = self._renderer(key, lambda: fm.MeshRenderer(custom.bgr, custom.alpha, custom._src_points(),
                                                             rings=(1.3, 1.8, 2.4)))
            r.render(img, lm)
        elif style == "hood" and cloak is not None:
            draw_mesh_hood(img, lm, cloak)
        elif style == "dragon-breath":
            mouth = lm[[fm.UPPER_LIP, fm.LOWER_LIP], :2].mean(axis=0)
            eyes = fm.anchor_points(lm)[:2].mean(axis=0)
            down = mouth - eyes
            down = down / max(1e-3, float(np.linalg.norm(down)))
            face_h = float(np.linalg.norm(lm[fm.FOREHEAD, :2] - lm[fm.CHIN, :2]))
            self.fire.draw(img, mouth, down, face_h, fm.mouth_open(lm))


# --------------------------------------------------------------------------
# Hood built directly from the 3D face landmarks (fits every face exactly)
# --------------------------------------------------------------------------

# Outer outline of the hood, right half, in face units:
# x in half-face-widths (to the side), y in face heights (up = +).
_HOOD_OUTLINE = [(0.0, 1.08), (0.6, 1.03), (1.18, 0.86), (1.6, 0.56), (1.84, 0.18),
                 (1.9, -0.2), (1.92, -0.55), (2.05, -0.85), (2.4, -1.1), (2.8, -1.32)]


def draw_mesh_hood(img: np.ndarray, lm: np.ndarray, cloak: "HoodedCloak") -> None:
    import face_mesh as fm
    H, W = img.shape[:2]
    oval = lm[fm.OVAL, :2].astype(np.float32)
    top, chin = lm[fm.FOREHEAD, :2], lm[fm.CHIN, :2]
    up = top - chin
    face_h = float(np.linalg.norm(up))
    if face_h < 10:
        return
    up /= face_h
    right = np.float32([-up[1], up[0]])
    if np.dot(right, lm[454, :2] - lm[234, :2]) < 0:       # make "right" point to image right
        right = -right
    half_w = float(np.linalg.norm(lm[454, :2] - lm[234, :2])) / 2
    centre = (top + chin) / 2

    def to_img(x, y):
        return centre + right * (x * half_w) + up * (y * face_h)

    outline = [to_img(x, y) for x, y in _HOOD_OUTLINE]
    outline += [to_img(-x, y) for x, y in reversed(_HOOD_OUTLINE)]
    outline = np.float32(outline)
    # face opening: the real face outline, a touch bigger so it covers the hairline
    oc = oval.mean(axis=0)
    opening = oc + (oval - oc) * 1.04

    x0, y0 = np.floor(np.minimum(outline.min(axis=0), opening.min(axis=0))).astype(int) - 4
    x1, y1 = np.ceil(np.maximum(outline.max(axis=0), opening.max(axis=0))).astype(int) + 4
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    rw, rh = x1 - x0, y1 - y0
    k = 0.25                                                  # masks + shading at quarter size
    sw, sh = max(4, int(rw * k)), max(4, int(rh * k))
    off = np.float32([x0, y0])

    def poly(p):
        return np.round((p - off) * k * 4).astype(np.int32)

    outer_m = np.zeros((sh, sw), np.uint8)
    cv2.fillPoly(outer_m, [poly(outline)], 255, cv2.LINE_AA, 2)
    open_m = np.zeros((sh, sw), np.uint8)
    cv2.fillPoly(open_m, [poly(opening)], 255, cv2.LINE_AA, 2)
    hood_m = cv2.subtract(outer_m, open_m)

    # pixel position along the face's up axis (for the bottom fade and the shadow)
    ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float32)
    px = xs / k + x0 - centre[0]
    py = ys / k + y0 - centre[1]
    along_up = (px * up[0] + py * up[1]) / face_h             # +0.5 = forehead, -0.5 = chin

    # depth shading: dark deep inside next to the face, darker at the outer rim
    d_open = cv2.distanceTransform(cv2.bitwise_not(open_m), cv2.DIST_L2, 3) / (half_w * k)
    d_outer = cv2.distanceTransform(outer_m, cv2.DIST_L2, 3) / (half_w * k)
    shade = (0.3 + 0.7 * np.clip(d_open / 0.55, 0, 1) ** 0.7) * (0.5 + 0.5 * np.clip(d_outer / 0.3, 0, 1))
    # light from above-front: the top of the hood is brighter, the sides fall off
    side = np.abs(px * right[0] + py * right[1]) / (half_w * 2.2)
    shade *= (1.0 + 0.25 * np.clip(along_up, 0, 1)) * (1.1 - 0.35 * np.clip(side, 0, 1))
    alpha = hood_m.astype(np.float32) / 255.0
    alpha *= np.clip((along_up + 1.3) / 0.35, 0, 1)           # melt into the robe at the bottom

    # shadow the hood casts on the face, strongest under its top edge
    d_in = cv2.distanceTransform(open_m, cv2.DIST_L2, 3) / (half_w * k)
    shadow = np.clip(1.0 - d_in / 0.28, 0, 1) ** 1.5 * (0.35 + 0.45 * np.clip(along_up + 0.2, 0, 1))
    shadow *= open_m.astype(np.float32) / 255.0

    size = (rw, rh)
    # scale up as 8-bit images (much faster than float)
    a8 = cv2.resize(cv2.convertScaleAbs(alpha, alpha=255), size, interpolation=cv2.INTER_LINEAR)
    s8 = cv2.resize(cv2.convertScaleAbs(shade, alpha=0.8 * 255), size, interpolation=cv2.INTER_LINEAR)
    sh8 = cv2.resize(cv2.convertScaleAbs(shadow, alpha=255), size, interpolation=cv2.INTER_LINEAR)
    alpha = a8.astype(np.float32) * (1 / 255.0)
    shadow = sh8.astype(np.float32) * (1 / 255.0)

    fabric = cloak.fabric_for(W, H)[y0:y1, x0:x1]
    cloth = cv2.multiply(fabric, cv2.merge([s8, s8, s8]), scale=1 / 255.0)
    roi = img[y0:y1, x0:x1]
    darker = cv2.multiply(roi, (0.25, 0.25, 0.25, 0))
    roi = cv2.blendLinear(darker, roi, shadow, 1.0 - shadow)
    img[y0:y1, x0:x1] = cv2.blendLinear(cloth, roi, alpha, 1.0 - alpha)
