"""Live video filters for streaming (applied on the laptop, per frame).

All filters are plain OpenCV/numpy and are tuned to stay well under the
33 ms frame budget at 1280x720. Colour work uses lookup tables (LUTs) that
are rebuilt only when a setting changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

STYLES = ("none", "mono", "sepia", "cool", "warm")


@dataclass(frozen=True)
class FilterSettings:
    brightness: int = 0        # -100 .. 100
    contrast: float = 1.0      # 0.5 .. 2.0
    saturation: float = 1.0    # 0.0 .. 2.0
    warmth: int = 0            # -50 (blue) .. 50 (orange)
    smooth: int = 0            # 0 .. 10  skin smoothing ("beauty")
    sharpen: float = 0.0       # 0 .. 2
    vignette: float = 0.0      # 0 .. 1   dark corners
    zoom: float = 1.0          # 1 .. 3   digital zoom (centre crop)
    style: str = "none"        # see STYLES
    name: str = field(default="custom", compare=False)


PRESETS: dict[str, FilterSettings] = {
    "none":      FilterSettings(name="none"),
    "natural":   FilterSettings(contrast=1.05, saturation=1.1, sharpen=0.3, name="natural"),
    "beauty":    FilterSettings(brightness=8, smooth=6, saturation=1.05, warmth=8, name="beauty"),
    "bright":    FilterSettings(brightness=25, contrast=1.1, saturation=1.1, name="bright"),
    "vivid":     FilterSettings(contrast=1.15, saturation=1.45, sharpen=0.4, name="vivid"),
    "warm":      FilterSettings(warmth=25, saturation=1.1, name="warm"),
    "cool":      FilterSettings(warmth=-25, contrast=1.05, name="cool"),
    "cinematic": FilterSettings(contrast=1.2, saturation=0.85, warmth=-8, vignette=0.55, name="cinematic"),
    "vintage":   FilterSettings(contrast=0.9, saturation=0.7, warmth=20, vignette=0.6, style="sepia", name="vintage"),
    "mono":      FilterSettings(contrast=1.2, style="mono", sharpen=0.3, name="mono"),
}
PRESET_ORDER = list(PRESETS)

_SEPIA = np.array([[0.131, 0.534, 0.272],
                   [0.168, 0.686, 0.349],
                   [0.189, 0.769, 0.393]], dtype=np.float32)  # BGR -> BGR


class FilterEngine:
    """Applies FilterSettings to BGR frames, caching LUTs and masks."""

    def __init__(self, settings: FilterSettings | None = None) -> None:
        self._lut_key = None
        self._lut: np.ndarray | None = None
        self._sat_key = None
        self._sat_lut: np.ndarray | None = None
        self._vig_key = None
        self._vig: np.ndarray | None = None
        self.settings = settings or PRESETS["none"]

    # ----- public -----

    def set(self, settings: FilterSettings) -> None:
        self.settings = settings

    def set_preset(self, name: str) -> None:
        self.settings = PRESETS[name]

    def next_preset(self, step: int = 1) -> str:
        try:
            i = PRESET_ORDER.index(self.settings.name)
        except ValueError:
            i = 0
        name = PRESET_ORDER[(i + step) % len(PRESET_ORDER)]
        self.set_preset(name)
        return name

    def adjust(self, **delta) -> None:
        """Nudge settings, e.g. adjust(brightness=+5). Result becomes 'custom'."""
        s = self.settings
        vals = {}
        for k, d in delta.items():
            vals[k] = getattr(s, k) + d
        s = replace(s, **vals, name="custom")
        self.settings = _clamp(s)

    def describe(self) -> str:
        s = self.settings
        if s.name != "custom":
            return s.name
        parts = ["custom"]
        if s.brightness: parts.append(f"bri {s.brightness:+d}")
        if s.contrast != 1.0: parts.append(f"con {s.contrast:.2f}")
        if s.saturation != 1.0: parts.append(f"sat {s.saturation:.2f}")
        if s.warmth: parts.append(f"warm {s.warmth:+d}")
        if s.smooth: parts.append(f"smooth {s.smooth}")
        if s.sharpen: parts.append(f"sharp {s.sharpen:.1f}")
        if s.vignette: parts.append(f"vig {s.vignette:.2f}")
        if s.zoom != 1.0: parts.append(f"zoom {s.zoom:.1f}x")
        if s.style != "none": parts.append(s.style)
        return " | ".join(parts)

    def is_identity(self) -> bool:
        return self.settings == PRESETS["none"]

    def apply(self, img: np.ndarray) -> np.ndarray:
        s = self.settings
        if s == PRESETS["none"]:
            return img
        h, w = img.shape[:2]

        if s.zoom > 1.0:
            img = _zoom(img, s.zoom)

        if s.smooth > 0:
            img = _smooth(img, s.smooth)

        if s.style == "mono":
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        elif s.style == "sepia":
            img = cv2.transform(img, _SEPIA)

        if s.saturation != 1.0 and s.style != "mono":
            img = self._saturate(img, s.saturation)

        img = cv2.LUT(img, self._color_lut(s))

        if s.sharpen > 0:
            blur = cv2.GaussianBlur(img, (0, 0), 2.0)
            img = cv2.addWeighted(img, 1.0 + s.sharpen, blur, -s.sharpen, 0)

        if s.vignette > 0:
            img = cv2.multiply(img, self._vignette(w, h, s.vignette), scale=1 / 255.0)

        return img

    # ----- cached helpers -----

    def _color_lut(self, s: FilterSettings) -> np.ndarray:
        key = (s.brightness, s.contrast, s.warmth, s.style)
        if key != self._lut_key:
            x = np.arange(256, dtype=np.float32)
            base = (x - 128.0) * s.contrast + 128.0 + s.brightness
            style_shift = {"cool": -15, "warm": 15}.get(s.style, 0)
            warm = s.warmth + style_shift
            b = base - warm * 0.6
            g = base + warm * 0.1
            r = base + warm * 0.6
            lut = np.stack([b, g, r], axis=1).clip(0, 255).astype(np.uint8)
            self._lut = lut.reshape(256, 1, 3)
            self._lut_key = key
        return self._lut

    def _saturate(self, img: np.ndarray, sat: float) -> np.ndarray:
        if sat != self._sat_key:
            x = np.arange(256, dtype=np.float32)
            self._sat_lut = (x * sat).clip(0, 255).astype(np.uint8)
            self._sat_key = sat
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], self._sat_lut)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _vignette(self, w: int, h: int, strength: float) -> np.ndarray:
        key = (w, h, round(strength, 3))
        if key != self._vig_key:
            kx = cv2.getGaussianKernel(w, w * 0.6)
            ky = cv2.getGaussianKernel(h, h * 0.6)
            m = ky @ kx.T
            m = m / m.max()
            m = 1.0 - strength * (1.0 - m) * 1.6
            m = np.clip(m, 0, 1)
            self._vig = cv2.merge([(m * 255).astype(np.uint8)] * 3)
            self._vig_key = key
        return self._vig


def _zoom(img: np.ndarray, z: float) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = int(w / z), int(h / z)
    x, y = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def _smooth(img: np.ndarray, level: int) -> np.ndarray:
    """Edge-preserving skin smoothing. Done at half size to stay fast."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    sigma = 20 + level * 8
    smooth = cv2.bilateralFilter(small, 7, sigma, sigma)
    smooth = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = min(0.85, level / 10.0)
    return cv2.addWeighted(smooth, alpha, img, 1.0 - alpha, 0)


def _clamp(s: FilterSettings) -> FilterSettings:
    return replace(
        s,
        brightness=int(max(-100, min(100, s.brightness))),
        contrast=round(max(0.5, min(2.0, s.contrast)), 2),
        saturation=round(max(0.0, min(2.0, s.saturation)), 2),
        warmth=int(max(-50, min(50, s.warmth))),
        smooth=int(max(0, min(10, s.smooth))),
        sharpen=round(max(0.0, min(2.0, s.sharpen)), 2),
        vignette=round(max(0.0, min(1.0, s.vignette)), 2),
        zoom=round(max(1.0, min(3.0, s.zoom)), 2),
        style=s.style if s.style in STYLES else "none",
    )
