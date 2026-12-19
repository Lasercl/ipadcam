"""Fun / "wow" effects for live streaming, including local AI models.

Everything runs on the laptop CPU with OpenCV - no cloud, no account.
AI models (ONNX) are downloaded once, on first use, into desktop/models/:

  * YuNet face detector (OpenCV Zoo, MIT)                      ~0.2 MB
  * PP-HumanSeg person segmentation (OpenCV Zoo, Apache-2.0)   ~6 MB
  * Fast neural style transfer (ONNX Model Zoo, BSD-3)         ~6.7 MB each

While a model downloads, the video keeps flowing (unaffected) with a small
progress label.
"""

from __future__ import annotations

import math
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

import hero_effects

_DEFAULT_CV_THREADS = cv2.getNumThreads()
LITERT_THREADS = 2   # leave CPU for OpenCV + OBS (measured best)
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
_STYLE = "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model"
MODELS = {
    "face": ("face_detection_yunet_2023mar.onnx", f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "person": ("human_segmentation_pphumanseg_2023mar.onnx",
               f"{_ZOO}/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx"),
    "clothes": ("selfie_multiclass_256x256.tflite",
                "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task"),
    "facemesh": ("face_landmarker.task",
                 "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                 "face_landmarker/float16/latest/face_landmarker.task"),
    "mosaic": ("mosaic-9.onnx", f"{_STYLE}/mosaic-9.onnx"),
    "candy": ("candy-9.onnx", f"{_STYLE}/candy-9.onnx"),
    "udnie": ("udnie-9.onnx", f"{_STYLE}/udnie-9.onnx"),
    "rain-princess": ("rain-princess-9.onnx", f"{_STYLE}/rain-princess-9.onnx"),
    "pointilism": ("pointilism-9.onnx", f"{_STYLE}/pointilism-9.onnx"),
}

# name -> (kind, description). kind: plain | person | face | art
EFFECTS: dict[str, tuple[str, str]] = {
    "none":          ("plain", "No effect"),
    "cartoon":       ("plain", "Cartoon / comic look"),
    "sketch":        ("plain", "Pencil sketch"),
    "thermal":       ("plain", "Thermal camera"),
    "nightvision":   ("plain", "Night-vision goggles"),
    "glitch":        ("plain", "Digital glitch"),
    "neon-edges":    ("plain", "Glowing neon outlines"),
    "pixel":         ("plain", "8-bit pixel art"),
    "bg-blur":       ("person", "AI: blur the background"),
    "bg-colorpop":   ("person", "AI: you in colour, background black & white"),
    "bg-replace":    ("person", "AI: replace the background (--background image)"),
    "neon-aura":     ("person", "AI: glowing aura around you"),
    "invisible":     ("person", "AI: you disappear (press C first to capture the empty room)"),
    "ghost":         ("person", "AI: you become a see-through ghost (press C first)"),
    "big-eyes":      ("face", "AI: huge cartoon eyes"),
    "shades":        ("face", "AI: cool sunglasses"),
    "face-pixel":    ("face", "AI: pixelate faces (privacy)"),
    "supervillain":  ("combo", "AI hero: steel mask, glowing eyes and green lightning"),
    "zeus":          ("zeus", "Finger gun: thumb folded = charge, lift thumb = lightning! (Z adds it to any effect)"),
    "magic-orb":     ("zeus", "Open hand = green orb, 4 fingers = throw, fist = hit the camera (O adds it)"),
    "dragon-breath": ("hero", "AI 3D: breathe fire when you open your mouth"),
    "custom-mask":   ("hero", "AI: YOUR OWN mask image on your face (--mask file.png)"),
    "custom-power":  ("combo", "AI: your own mask image plus green lightning (--mask file.png)"),
    "outfit":        ("outfit", "AI: changes the colour of the clothes you wear (press K for colour)"),
    "hooded-cloak":  ("cloak", "AI: hooded cloak - your real clothes become the robe (K = colour)"),
    "iron-mask":     ("hero", "AI hero: steel battle mask with glowing eyes"),
    "laser-eyes":    ("hero", "AI hero: glowing laser eyes"),
    "cyber-visor":   ("hero", "AI hero: cyber visor with HUD"),
    "hero-mask":     ("hero", "AI hero: red masked-vigilante eye mask"),
    "power-aura":    ("person", "AI hero: crackling lightning around your body"),
    "art-mosaic":    ("art", "AI painting: stained-glass mosaic"),
    "art-candy":     ("art", "AI painting: candy colours"),
    "art-udnie":     ("art", "AI painting: abstract (Udnie)"),
    "art-rain-princess": ("art", "AI painting: rain princess"),
    "art-pointilism": ("art", "AI painting: pointillism"),
}
EFFECT_ORDER = list(EFFECTS)


# --------------------------------------------------------------------------
# Model download (background thread)
# --------------------------------------------------------------------------

class ModelStore:
    def __init__(self, log=print) -> None:
        self.log = log
        self.lock = threading.Lock()
        self.progress: dict[str, float] = {}   # key -> 0..1 while downloading
        self.failed: dict[str, str] = {}

    def path(self, key: str) -> str:
        return os.path.join(MODEL_DIR, MODELS[key][0])

    def ready(self, key: str) -> bool:
        return os.path.isfile(self.path(key))

    def ensure(self, key: str) -> bool:
        """True if the model is on disk; otherwise starts a download."""
        if self.ready(key):
            return True
        with self.lock:
            if key in self.progress or key in self.failed:
                return False
            self.progress[key] = 0.0
        threading.Thread(target=self._download, args=(key,), daemon=True).start()
        return False

    def status(self, key: str) -> str:
        with self.lock:
            if key in self.failed:
                return f"AI model download failed: {self.failed[key]}"
            p = self.progress.get(key)
        return f"Downloading AI model... {int((p or 0) * 100)}%"

    def _download(self, key: str) -> None:
        fname, url = MODELS[key]
        os.makedirs(MODEL_DIR, exist_ok=True)
        tmp = self.path(key) + ".part"
        self.log(f"Downloading AI model '{key}' ({fname}) - one time only...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "iPadCam"})
            with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(64 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        with self.lock:
                            self.progress[key] = done / total
            os.replace(tmp, self.path(key))
            self.log(f"AI model '{key}' ready.")
        except Exception as e:  # network errors, HTTP errors, disk errors
            try:
                os.remove(tmp)
            except OSError:
                pass
            with self.lock:
                self.failed[key] = str(e)
            self.log(f"Could not download AI model '{key}': {e}. Check the internet connection.")
        finally:
            with self.lock:
                self.progress.pop(key, None)


# --------------------------------------------------------------------------
# AI helpers
# --------------------------------------------------------------------------

class PersonSegmenter:
    """PP-HumanSeg: returns a soft person mask (float32 0..1) at frame size."""

    SIZE = 192

    def __init__(self, path: str) -> None:
        self.net = cv2.dnn.readNetFromONNX(path)
        self.prev: np.ndarray | None = None

    def mask(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x = cv2.resize(img, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(x, 1 / 127.5, (self.SIZE, self.SIZE), (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]
        prob = 1.0 / (1.0 + np.exp(out[0] - out[1]))          # softmax of 2 classes
        prob = cv2.GaussianBlur(prob.astype(np.float32), (5, 5), 0)
        if self.prev is not None:
            prob = cv2.addWeighted(prob, 0.6, self.prev, 0.4, 0)   # less flicker
        self.prev = prob
        # sharpen the soft edge a little (done at model size: cheap)
        prob = np.clip((prob - 0.5) * 2.5 + 0.5, 0, 1)
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


class FaceFinder:
    """YuNet face detector. Returns rows of [x,y,w,h, rEye(x,y), lEye(x,y), nose, rMouth, lMouth, score]."""

    DET_W = 512   # webcam faces are big; smaller input = faster

    def __init__(self, path: str) -> None:
        self.det = cv2.FaceDetectorYN.create(path, "", (self.DET_W, 360), 0.7, 0.3, 20)
        self.size = (0, 0)

    def find(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        s = self.DET_W / w
        dw, dh = self.DET_W, max(16, int(h * s))
        if self.size != (dw, dh):
            self.det.setInputSize((dw, dh))
            self.size = (dw, dh)
        _, faces = self.det.detect(cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA))
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.copy()
        faces[:, :14] /= s
        return faces


class StyleWorker:
    """Runs a neural style-transfer model in its own thread (it is ~8 fps on
    CPU), so the stream itself stays at full frame rate."""

    W, H = 384, 216

    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.pending: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, img: np.ndarray) -> None:
        with self.cond:
            self.pending = img
            self.cond.notify()

    def latest(self) -> np.ndarray | None:
        with self.lock:
            return self.result

    def stop(self) -> None:
        with self.cond:
            self.stopped = True
            self.cond.notify()

    def _run(self) -> None:
        net = cv2.dnn.readNetFromONNX(self.path)
        while True:
            with self.cond:
                while self.pending is None and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                img, self.pending = self.pending, None
            blob = cv2.dnn.blobFromImage(img, 1.0, (self.W, self.H), swapRB=True)
            net.setInput(blob)
            out = net.forward()[0].transpose(1, 2, 0)
            styled = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            with self.lock:
                self.result = styled


class ClothesWorker:
    """MediaPipe multi-class selfie segmenter (Apache-2.0) via LiteRT, in its
    own thread (~50 ms per run on CPU) so the stream stays at 30 fps.
    Classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other."""

    SIZE = 256

    def __init__(self, path: str) -> None:
        from ai_edge_litert.interpreter import Interpreter  # optional dependency

        self.it = Interpreter(model_path=path, num_threads=LITERT_THREADS)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]
        self.cond = threading.Condition()
        self.pending: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, img: np.ndarray, ref_gray: np.ndarray) -> None:
        """`ref_gray` is the motion-tracker image of this same frame; it comes
        back with the result so the mask can be moved to where things are now."""
        small = cv2.resize(img, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA)
        with self.cond:
            self.pending = (small, ref_gray)
            self.cond.notify()

    def latest(self):
        """(clothes probability 256x256, reference gray) or None."""
        with self.cond:
            return self.result

    def stop(self) -> None:
        with self.cond:
            self.stopped = True
            self.cond.notify()

    def _run(self) -> None:
        prev = None
        while True:
            with self.cond:
                while self.pending is None and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                (small, ref), self.pending = self.pending, None
            x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            self.it.set_tensor(self.inp, x[None])
            self.it.invoke()
            logits = self.it.get_tensor(self.out)[0]
            e = np.exp(logits - logits.max(axis=-1, keepdims=True))
            total = e.sum(axis=-1)
            clothes = (e[:, :, 4] / total).astype(np.float32)
            skin = ((e[:, :, 2] + e[:, :, 3]) / total).astype(np.float32)   # body + face skin
            clothes = cv2.GaussianBlur(clothes, (5, 5), 0)
            if prev is not None:
                clothes = cv2.addWeighted(clothes, 0.7, prev, 0.3, 0)
            prev = clothes
            table = _colour_model(small, clothes) + _skin_model(small, skin, clothes)
            with self.cond:
                self.result = (clothes, ref, table)


BINS = 32   # colour-model resolution per channel (LAB a/b)


def _ab_index(bgr: np.ndarray) -> np.ndarray:
    """Index into the BINS x BINS colour table, from LAB a/b (ignores
    lightness, so shadows and highlights don't matter)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    shift = 8 - int(math.log2(BINS))
    return (lab[:, :, 1] >> shift).astype(np.int32) * BINS + (lab[:, :, 2] >> shift)


def _colour_model(small_bgr: np.ndarray, clothes: np.ndarray):
    """Learn which colours are clothes and which are skin/background.
    Returns (table of P(clothes | colour), confidence table)."""
    idx = _ab_index(small_bgr).ravel()
    p = clothes.ravel().astype(np.float64)
    hc = np.bincount(idx, weights=p, minlength=BINS * BINS).reshape(BINS, BINS)
    ho = np.bincount(idx, weights=1.0 - p, minlength=BINS * BINS).reshape(BINS, BINS)
    hc = cv2.GaussianBlur(hc.astype(np.float32), (3, 3), 0)
    ho = cv2.GaussianBlur(ho.astype(np.float32), (3, 3), 0)
    # confident only for colours we have really seen (a few dozen pixels is
    # enough - skin is often only the face and hands)
    seen = np.clip((hc + ho) / 25.0, 0, 1)
    hc /= max(1e-6, float(hc.sum()))
    ho /= max(1e-6, float(ho.sum()))
    prob = (hc + 1e-5) / (hc + ho + 2e-5)
    return prob.astype(np.float32).ravel(), seen.astype(np.float32).ravel()


def _skin_model(small_bgr: np.ndarray, skin: np.ndarray, clothes: np.ndarray):
    """Skin-vs-clothes colour model: P(skin | colour) comparing only your skin
    with your clothes (background is ignored, so skin is not drowned out)."""
    idx = _ab_index(small_bgr).ravel()
    hs = np.bincount(idx, weights=skin.ravel().astype(np.float64), minlength=BINS * BINS).reshape(BINS, BINS)
    hc = np.bincount(idx, weights=clothes.ravel().astype(np.float64), minlength=BINS * BINS).reshape(BINS, BINS)
    hs = cv2.GaussianBlur(hs.astype(np.float32), (3, 3), 0)
    hc = cv2.GaussianBlur(hc.astype(np.float32), (3, 3), 0)
    if float(hs.sum()) < 40:          # hardly any skin visible: no opinion
        z = np.zeros(BINS * BINS, np.float32)
        return z, z, 1.0
    seen = np.clip(hs / 8.0, 0, 1)    # colours really seen on your skin
    # A colour counts as skin when it is typical of your skin (density
    # compared with the shirt) AND it doesn't also cover a big part of your
    # shirt (raw pixel counts) - so a skin-coloured shirt is left alone.
    dense = (hs / float(hs.sum()) + 1e-6) / (hs / float(hs.sum()) + hc / max(1e-6, float(hc.sum())) + 2e-6)
    raw = (hs + 1e-3) / (hs + hc + 2e-3)
    prob = np.clip((dense - 0.6) / 0.25, 0, 1) * np.clip((raw - 0.2) / 0.2, 0, 1)
    threshold = 0.0
    return prob.astype(np.float32).ravel(), seen.astype(np.float32).ravel(), threshold


class FaceWorker:
    """Runs the YuNet face detector in its own thread. Results come back with
    the frame they were found on, so they can be moved to the current frame."""

    def __init__(self, finder: "FaceFinder") -> None:
        self.finder = finder
        self.cond = threading.Condition()
        self.pending = None
        self.result = None
        self.seq = 0
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, img: np.ndarray, ref_gray: np.ndarray) -> None:
        with self.cond:
            self.pending = (img, ref_gray)
            self.cond.notify()

    def latest(self):
        """(sequence number, faces, reference gray) or None."""
        with self.cond:
            return self.result

    def _run(self) -> None:
        while True:
            with self.cond:
                while self.pending is None and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                (img, ref), self.pending = self.pending, None
            faces = self.finder.find(img)
            with self.cond:
                self.seq += 1
                self.result = (self.seq, faces, ref)


class MotionTracker:
    """Cheap dense optical flow (DIS, ~1.3 ms at 320x180). Used to move AI
    results that are a few frames old to where things are *now*."""

    W = 320

    def __init__(self) -> None:
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.cur: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.scale = 1.0
        self._grid = None
        self.cur_bgr: np.ndarray | None = None

    def update(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        self.scale = self.W / w
        size = (self.W, max(16, int(h * self.scale)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.prev = self.cur if self.cur is not None and self.cur.shape == g.shape else None
        self.cur = g
        self.cur_bgr = small
        return g

    def _map(self, flow: np.ndarray):
        h, w = flow.shape[:2]
        if self._grid is None or self._grid[0].shape != (h, w):
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid = (gx, gy)
        return self._grid[0] + flow[:, :, 0], self._grid[1] + flow[:, :, 1]

    def align(self, mask: np.ndarray, ref_gray: np.ndarray) -> np.ndarray:
        """Move `mask` (computed on the frame `ref_gray`) onto the current frame."""
        if self.cur is None or ref_gray is None or ref_gray.shape != self.cur.shape:
            return mask
        h, w = self.cur.shape
        m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        if ref_gray is self.cur:
            return m
        flow = self.dis.calc(self.cur, ref_gray, None)          # current -> reference
        mx, my = self._map(flow)
        return cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def move_points(self, pts: np.ndarray, ref_gray: np.ndarray | None = None) -> np.ndarray:
        """Move points that were found on `ref_gray` (default: the previous
        frame) to where they are in the current frame."""
        ref = self.prev if ref_gray is None else ref_gray
        if ref is None or self.cur is None or ref.shape != self.cur.shape or ref is self.cur:
            return pts
        flow = self.dis.calc(self.cur, ref, None)               # current -> reference
        h, w = flow.shape[:2]
        out = pts.copy()
        for i, (x, y) in enumerate(pts):
            sx, sy = int(np.clip(x * self.scale, 0, w - 1)), int(np.clip(y * self.scale, 0, h - 1))
            y0, y1, x0, x1 = max(0, sy - 2), min(h, sy + 3), max(0, sx - 2), min(w, sx + 3)
            f = np.median(flow[y0:y1, x0:x1].reshape(-1, 2), axis=0)
            out[i] = (x - f[0] / self.scale, y - f[1] / self.scale)
        return out


_DYE_LUTS: dict = {}


def _dye_lut(color) -> np.ndarray:
    """256-entry table: lightness -> BGR of `color` at that lightness (LAB)."""
    key = tuple(int(c) for c in color)
    if key not in _DYE_LUTS:
        target = cv2.cvtColor(np.uint8([[key]]), cv2.COLOR_BGR2LAB)[0, 0]
        lab = np.zeros((256, 1, 3), np.uint8)
        lab[:, 0, 0] = np.arange(256)
        lab[:, 0, 1], lab[:, 0, 2] = target[1], target[2]
        _DYE_LUTS[key] = (cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), float(target[0]))
    return _DYE_LUTS[key]


def zeus_mod_unset():
    import zeus
    return zeus.UNSET


def hero_effects_points(lm: np.ndarray) -> np.ndarray:
    import face_mesh
    return face_mesh.anchor_points(lm)


def recolor_clothes(img: np.ndarray, prob: np.ndarray, color) -> np.ndarray:
    """Give the clothes a new colour but keep their real light, shadows,
    wrinkles and texture: only the hue changes, the lightness stays.
    Only the area around the clothes is processed (faster)."""
    h, w = img.shape[:2]
    m_small = np.clip((prob.astype(np.float32) - 0.35) * 2.2, 0, 1)
    sh, sw = m_small.shape
    ys, xs = np.nonzero(m_small > 0.02)
    if len(xs) < 4:
        return img
    fx, fy = w / sw, h / sh
    x0, x1 = max(0, int((xs.min() - 2) * fx)), min(w, int((xs.max() + 3) * fx))
    y0, y1 = max(0, int((ys.min() - 2) * fy)), min(h, int((ys.max() + 3) * fy))
    # scale up only the part of the mask that covers the clothes
    sx0, sx1 = int(x0 / fx), min(sw, int(np.ceil(x1 / fx)) + 1)
    sy0, sy1 = int(y0 / fy), min(sh, int(np.ceil(y1 / fy)) + 1)
    part = cv2.resize(m_small[sy0:sy1, sx0:sx1], (int((sx1 - sx0) * fx), int((sy1 - sy0) * fy)),
                      interpolation=cv2.INTER_LINEAR)
    ox, oy = x0 - int(sx0 * fx), y0 - int(sy0 * fy)
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    ph, pw = min(part.shape[0] - oy, y1 - y0), min(part.shape[1] - ox, x1 - x0)
    m[:ph, :pw] = part[oy:oy + ph, ox:ox + pw]
    roi = img[y0:y1, x0:x1]
    lut, target_l = _dye_lut(color)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    wsum = float(m_small.sum())
    small_g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    mean_l = float((small_g.astype(np.float32) * m_small).sum() / max(1e-3, wsum))
    # keep the detail of the real fabric, move its brightness to the new colour
    new_l = cv2.convertScaleAbs(gray, alpha=0.85, beta=target_l - 0.85 * mean_l)
    dyed = cv2.LUT(cv2.merge([new_l, new_l, new_l]), lut)
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.blendLinear(dyed, roi, m, 1.0 - m)
    return out


# --------------------------------------------------------------------------
# The effect engine
# --------------------------------------------------------------------------

class EffectEngine:
    def __init__(self, name: str = "none", background: str | None = None, log=print,
                 mask: str | None = None, mask_scale: float = 1.0, mask_up: float = 0.0,
                 cloak_color: str = "green") -> None:
        self.log = log
        self.models = ModelStore(log)
        self.name = "none"
        self._seg: PersonSegmenter | None = None
        self._face: FaceFinder | None = None
        self._style: StyleWorker | None = None
        self._style_key: str | None = None
        self._bg_image = cv2.imread(background) if background else None
        if background and self._bg_image is None:
            log(f"Could not read background image '{background}', using the built-in one.")
        self._bg_cache: tuple | None = None
        self._plate: np.ndarray | None = None          # captured empty room
        self._capture_at: float | None = None
        self._smoother = hero_effects.FaceSmoother()
        self.custom: hero_effects.CustomMask | None = None
        self.cloak = hero_effects.HoodedCloak(cloak_color)
        self._clothes: ClothesWorker | None = None
        self._motion = MotionTracker()
        self._mesh = None
        self._mesh_error: str | None = None
        self.zeus_on = False
        self.orb_on = False
        self._orb = None
        self._hand = None
        self._hand_failed = False
        self.zeus_clear_hand = False      # keep other effects' lightning off the Zeus hand (look only)
        self._pool = None
        self.zeus_debug: str | None = None
        self._zeus = None
        self._zeus_n = 0
        self._zeus_face = None
        self._mesh_fx = hero_effects.MeshEffects()
        self._near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._face_worker: FaceWorker | None = None
        self._face_seq = 0
        self._cloak_pts: np.ndarray | None = None
        self._clothes_error: str | None = None
        if mask:
            try:
                self.custom = hero_effects.CustomMask(mask, mask_scale, mask_up)
                if self.custom.warning:
                    log(f"Mask image: {self.custom.warning}")
            except ValueError as e:
                log(f"Could not load mask image: {e}")
        self._frame_n = 0
        self._last_faces: np.ndarray | None = None
        self._mask_n = 0
        self._last_mask: np.ndarray | None = None
        self.set(name)

    # ----- selection -----

    def set(self, name: str) -> None:
        if name not in EFFECTS:
            name = "none"
        self.name = name
        # With a background AI running, fewer OpenCV threads is faster
        # (measured: they otherwise fight over the CPU cores).
        busy = EFFECTS[name][0] in ("outfit", "cloak", "art")
        cv2.setNumThreads(2 if busy else _DEFAULT_CV_THREADS)
        if not name.startswith("art-") and self._style is not None:
            self._style.stop()
            self._style, self._style_key = None, None
        kind = EFFECTS[name][0]
        if kind in ("outfit", "cloak"):
            self.models.ensure("clothes")
        if kind in ("person", "combo", "cloak"):
            self.models.ensure("person")
        if kind in ("face", "hero", "combo", "cloak", "zeus"):
            self.models.ensure("face")
        if kind == "zeus":
            self.models.ensure("hand")       # zeus and magic-orb
        if kind in ("hero", "combo", "cloak") or name in ("big-eyes", "shades"):
            self.models.ensure("facemesh")
        if kind == "art":
            self.models.ensure(name[4:])

    def step(self, delta: int) -> str:
        i = EFFECT_ORDER.index(self.name)
        self.set(EFFECT_ORDER[(i + delta) % len(EFFECT_ORDER)])
        return self.name

    def describe(self) -> str:
        return f"{self.name} - {EFFECTS[self.name][1]}"

    def capture_background(self, delay: float = 3.0) -> None:
        """Capture the empty room after a countdown (time to step out of view)."""
        self._capture_at = time.monotonic() + delay
        self.log(f"Capturing the background in {delay:.0f} s - step out of the camera view!")

    # ----- per frame -----

    # ----- Zeus lightning (works on top of any effect) -----

    def toggle_zeus(self) -> bool:
        self.zeus_on = not self.zeus_on
        if self.zeus_on and self._zeus is None:
            import zeus
            self._zeus = zeus.ZeusPower(self.log, debug_path=self.zeus_debug)
        if self.zeus_on:
            self.models.ensure("hand")
        return self.zeus_on

    def _zeus_hand_box(self, img: np.ndarray):
        """Outline of the Zeus hand (kept free of other effects' lightning) -
        only while the finger gun is active, and only the hand itself."""
        z = self._zeus
        if not self.zeus_clear_hand:      # off by default: Zeus reads the clean camera anyway
            return None
        if not (self.zeus_on or self.name == "zeus") or z is None or z.hand is None:
            return None
        lm = z.hand.prev
        if lm is None or not getattr(z, "gun_on", False):
            return None
        hull = cv2.convexHull(lm[:, :2].astype(np.float32)).reshape(-1, 2)
        h, w = img.shape[:2]
        if cv2.contourArea(hull) > w * h * 0.25:            # hand right at the lens: leave the aura alone
            return None
        return hull

    def _face_box(self, img: np.ndarray):
        """Where the face is (so turning your head doesn't throw lightning)."""
        if self._mesh is not None and self._mesh.prev is not None:
            xy = self._mesh.prev[:468, :2]
            x0, y0 = xy.min(axis=0)
            x1, y1 = xy.max(axis=0)
            return (x0, y0, x1, y1)
        self._zeus_n += 1
        face = self._get_face()
        if face is not None and (self._zeus_n % 4 == 0 or self._zeus_face is None):
            faces = face.find(img)
            if len(faces):
                x, y, fw, fh = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))][:4]
                self._zeus_face = (x, y, x + fw, y + fh)
            else:
                self._zeus_face = None
        return self._zeus_face

    def toggle_orb(self) -> bool:
        self.orb_on = not self.orb_on
        if self.orb_on:
            self.models.ensure("hand")
        return self.orb_on

    def _shared_hand(self):
        """One hand tracker for all hand powers (Zeus, magic orb)."""
        if self._hand is None and not self._hand_failed and self.models.ensure("hand"):
            try:
                import hand_tracker
                self._hand = hand_tracker.HandTracker(self.models.path("hand"))
            except Exception as e:
                self._hand_failed = True
                self.log(f"Hand tracking unavailable: {e}")
        return self._hand

    def apply(self, img: np.ndarray) -> np.ndarray:
        zeus_active = self.zeus_on or self.name == "zeus"
        orb_active = self.orb_on or self.name == "magic-orb"
        if zeus_active and self._zeus is None:
            import zeus
            self._zeus = zeus.ZeusPower(self.log, debug_path=self.zeus_debug)
        if orb_active and self._orb is None:
            import magic
            self._orb = magic.MagicOrb(self.log)
            self.log("Magic orb: open hand = grow it, fold your thumb in (4 fingers) = throw, fist = hit the camera!")
        hand = self._shared_hand() if (zeus_active or orb_active) else None
        if hand is not None:
            if zeus_active and self._zeus.hand is not hand:
                self._zeus.hand = hand
                self.log("Zeus: finger gun with thumb folded = charge, lift your thumb = SHOOT!")
            if orb_active:
                self._orb.hand = hand
        hand_job = None
        if hand is not None:
            # multitasking: read the hand from the CLEAN camera picture on a
            # second CPU core while this core puts the effect on the picture
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand")
            hand_job = self._pool.submit(hand.track, img)
        out = self._apply_effect(img)
        lm = hand_job.result() if hand_job is not None else None
        # same frame on both paths, so the hand position copies straight over
        if zeus_active:
            out = self._zeus.update(out, self._face_box(img), source=img,
                                    hand_lm=lm if hand is not None else zeus_mod_unset())
        if orb_active:
            out = self._orb.update(out, source=img, hand_lm=lm)
        return out

    def _apply_effect(self, img: np.ndarray) -> np.ndarray:
        if self._capture_at is not None:
            left = self._capture_at - time.monotonic()
            if left <= 0:
                self._plate = img.copy()
                self._capture_at = None
                self.log("Background captured. Step back in!")
            else:
                return _label(img, f"Capturing background in {math.ceil(left)}... step out of view", big=True)

        kind, _ = EFFECTS[self.name]
        if self.name in ("none", "zeus", "magic-orb"):
            return img
        if kind == "plain":
            return _PLAIN[self.name](img)
        if kind == "person":
            seg = self._get_seg()
            if seg is None:
                return _label(img, self.models.status("person"))
            return self._person_effect(img, self._mask(seg, img))
        if kind == "face":
            face = self._get_face()
            if face is None:
                return _label(img, self.models.status("face"))
            mesh = self._get_mesh() if self.name in ("big-eyes", "shades") else None
            if mesh is not None:
                lm = mesh.track(img)
                out = img.copy()
                if lm is not None:
                    if self.name == "shades":
                        self._mesh_fx.draw("shades", out, lm)
                    else:
                        self._mesh_big_eyes(out, lm)
                return out
            return self._face_effect(img, face.find(img))
        if kind == "hero":
            face = self._get_face()
            if face is None:
                return _label(img, self.models.status("face"))
            mesh = self._get_mesh()
            if mesh is not None:
                lm = mesh.track(img)
                out = img.copy()
                if lm is not None:
                    if self.name == "custom-mask" and self.custom is None:
                        return _label(out, "No mask image: start with  run.bat --effect custom-mask --mask yourmask.png")
                    self._mesh_fx.draw(self.name, out, lm, custom=self.custom)
                return out
            if self.name == "dragon-breath":
                return _label(img, self._mesh_status())
            return self._hero(img.copy(), face.find(img))
        if kind == "combo":
            seg, face = self._get_seg(), self._get_face()
            if seg is None or face is None:
                return _label(img, self.models.status("person" if seg is None else "face"))
            style = "custom-mask" if self.name == "custom-power" else "iron-mask"
            mesh = self._get_mesh()
            if mesh is not None:
                lm = mesh.track(img)
                out = hero_effects.power_aura(img, self._mask(seg, img), color=(60, 255, 90), darken=0.3, exclude=self._zeus_hand_box(img))
                if lm is not None:
                    if style == "custom-mask" and self.custom is None:
                        return _label(out, "No mask image: start with  run.bat --effect custom-power --mask yourmask.png")
                    self._mesh_fx.draw(style, out, lm, custom=self.custom)
                return out
            self._frame_n += 1
            if self._frame_n % 2 == 0 or self._last_faces is None:
                self._last_faces = face.find(img)      # every other frame: keeps 30 fps
            faces = self._last_faces
            out = hero_effects.power_aura(img, self._mask(seg, img), color=(60, 255, 90), darken=0.3, exclude=self._zeus_hand_box(img))
            return self._hero(out, faces, style=style)
        if kind == "outfit":
            cw = self._get_clothes()
            if cw is None:
                return _label(img, self._clothes_status())
            prob = self._clothes_now(cw, img)
            if prob is None:
                return _label(img, "Starting clothes AI...")
            return recolor_clothes(img, prob, self.cloak.color)
        if kind == "cloak":
            seg, face = self._get_seg(), self._get_face()
            if seg is None or face is None:
                return _label(img, self.models.status("person" if seg is None else "face"))
            cw = self._get_clothes()
            if cw is not None:
                clothes = self._clothes_now(cw, img)
            else:
                clothes = None
                self._motion.update(img)
            if clothes is None and cw is not None:
                return _label(img, "Starting clothes AI...")
            mesh = self._get_mesh()
            if mesh is not None:
                lm = mesh.track(img)
                if clothes is not None:
                    out = recolor_clothes(img, clothes, self.cloak.color)
                else:
                    out = self.cloak.draw(img, self._mask(seg, img), hero_effects_points(lm)) if lm is not None else img.copy()
                    if lm is not None:
                        return out
                if lm is not None:
                    self._mesh_fx.draw("hood", out, lm, cloak=self.cloak)
                return out
            # face: found in the background, followed with optical flow every frame
            if self._face_worker is None:
                self._face_worker = FaceWorker(FaceFinder(self.models.path("face")))
            if self._cloak_pts is not None:
                self._cloak_pts = self._motion.move_points(self._cloak_pts)
            self._face_worker.submit(img, self._motion.cur)
            res = self._face_worker.latest()
            if res is not None and res[0] != self._face_seq:
                self._face_seq, faces, ref = res
                if len(faces):
                    big = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
                    found = self._motion.move_points(self._smoother.points(big), ref)
                    self._cloak_pts = found
                    self._smoother.prev = found
                else:
                    self._cloak_pts, self._smoother.prev = None, None
            if clothes is not None:
                # realistic: your own clothes are dyed, then the hood goes on
                out = recolor_clothes(img, clothes, self.cloak.color)
                return self.cloak.draw_hood(out, self._cloak_pts) if self._cloak_pts is not None else out
            if self._cloak_pts is None:
                return img
            return self.cloak.draw(img, self._mask(seg, img), self._cloak_pts)
        if kind == "art":
            return self._art(img)
        return img

    _HEAVY = ("power-aura", "neon-aura", "supervillain", "custom-power", "hooded-cloak")

    def _draw_custom(self, out: np.ndarray, pts: np.ndarray) -> None:
        self.custom.draw(out, pts)

    def adjust_mask(self, scale: float = 0.0, up: float = 0.0) -> str | None:
        if self.custom is None:
            return None
        return self.custom.adjust(scale, up)

    def _mask(self, seg: "PersonSegmenter", img: np.ndarray) -> np.ndarray:
        """Person mask. Heavy effects reuse it every other frame to keep 30 fps."""
        self._mask_n += 1
        if (self.name not in self._HEAVY or self._last_mask is None or self._mask_n % 2 == 0
                or self._last_mask.shape[:2] != img.shape[:2]):
            self._last_mask = seg.mask(img)
        return self._last_mask

    def _hero(self, out: np.ndarray, faces: np.ndarray, style: str | None = None) -> np.ndarray:
        style = style or self.name
        if style == "custom-mask" and self.custom is None:
            return _label(out, "No mask image: start with  run.bat --effect custom-mask --mask yourmask.png")
        if len(faces) == 0:
            self._smoother.prev = None
            return out
        order = np.argsort(-faces[:, 2] * faces[:, 3])           # biggest face first
        for n, i in enumerate(order[:4]):
            f = faces[i]
            pts = self._smoother.points(f) if n == 0 else hero_effects.FaceSmoother().points(f)
            {"iron-mask": hero_effects.iron_mask, "laser-eyes": hero_effects.laser_eyes,
             "cyber-visor": hero_effects.cyber_visor, "hero-mask": hero_effects.hero_mask,
             "custom-mask": self._draw_custom}[style](out, pts)
        return out

    # ----- lazy model loading -----

    def _get_seg(self) -> PersonSegmenter | None:
        if self._seg is None and self.models.ensure("person"):
            self._seg = PersonSegmenter(self.models.path("person"))
        return self._seg

    def _get_clothes(self) -> "ClothesWorker | None":
        if self._clothes is None and not self._clothes_error and self.models.ensure("clothes"):
            try:
                self._clothes = ClothesWorker(self.models.path("clothes"))
            except ImportError:
                self._clothes_error = "Clothes AI needs 'ai-edge-litert': run  pip install ai-edge-litert  (run.bat does it)"
                self.log(self._clothes_error)
            except Exception as e:
                self._clothes_error = f"Clothes AI failed to start: {e}"
                self.log(self._clothes_error)
        return self._clothes

    def _get_mesh(self):
        """3D face mesh tracker, or None (then the 2D versions are used)."""
        if self._mesh is None and not self._mesh_error and self.models.ensure("facemesh") \
                and self.models.ensure("face"):
            try:
                import face_mesh
                self._mesh = face_mesh.FaceMeshTracker(self.models.path("facemesh"),
                                                       FaceFinder(self.models.path("face")))
            except ImportError:
                self._mesh_error = "3D face mesh needs 'ai-edge-litert' (run.bat installs it)"
                self.log(self._mesh_error)
            except Exception as e:
                self._mesh_error = f"3D face mesh failed to start: {e}"
                self.log(self._mesh_error)
        return self._mesh

    def _mesh_status(self) -> str:
        return self._mesh_error or self.models.status("facemesh")

    def _mesh_big_eyes(self, out: np.ndarray, lm: np.ndarray) -> None:
        import face_mesh as fm
        for iris, corners in ((fm.R_IRIS, fm.R_EYE_CORNERS), (fm.L_IRIS, fm.L_EYE_CORNERS)):
            width = float(np.linalg.norm(lm[corners[0], :2] - lm[corners[1], :2]))
            _bulge(out, float(lm[iris, 0]), float(lm[iris, 1]), width * 0.85, 0.55)

    def _clothes_now(self, cw: "ClothesWorker", img: np.ndarray) -> np.ndarray | None:
        """Clothes mask lined up with *this* frame (AI result + optical flow)."""
        g = self._motion.update(img)
        cw.submit(img, g)
        res = cw.latest()
        if res is None:
            return None
        prob, ref, (table, seen, skin_table, skin_seen, skin_thr) = res
        aligned = self._motion.align(prob, ref)
        if self._motion.cur_bgr is None or aligned.shape != self._motion.cur.shape:
            return aligned
        # Per-frame colour check: is this pixel's colour a clothes colour?
        # Reacts instantly (a hand in front of the shirt is skin-coloured, a
        # fast-moving sleeve is still clothes-coloured), but only near where
        # the (flow-aligned) AI says the clothes are.
        idx = _ab_index(self._motion.cur_bgr)
        colour = table[idx]
        # only colours that are clearly clothes / clearly not clothes get a say
        conf = np.clip((np.abs(colour * 2.0 - 1.0) - 0.4) / 0.4, 0, 1) * seen[idx]
        near = cv2.dilate((aligned > 0.3).astype(np.uint8), self._near_kernel)
        is_clothes = np.where(colour > 0.5, conf, 0.0)
        not_clothes = np.where(colour < 0.5, conf, 0.0)
        mixed = np.maximum(aligned * (1.0 - not_clothes), is_clothes)
        # Your own skin colour (learned from your face, neck and hands): a hand
        # in front of the shirt is removed straight away.
        skin_p = skin_table[idx]
        skin_conf = np.clip(skin_p - skin_thr, 0, 1) * skin_seen[idx]
        mixed = mixed * (1.0 - skin_conf)
        return (mixed * near).astype(np.float32)

    def _clothes_status(self) -> str:
        return self._clothes_error or self.models.status("clothes")

    def _get_face(self) -> FaceFinder | None:
        if self._face is None and self.models.ensure("face"):
            self._face = FaceFinder(self.models.path("face"))
        return self._face

    # ----- person effects -----

    def _person_effect(self, img: np.ndarray, m: np.ndarray) -> np.ndarray:
        if self.name == "bg-blur":
            small = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4))
            bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (img.shape[1], img.shape[0]))
        elif self.name == "bg-colorpop":
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bg = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        elif self.name == "bg-replace":
            bg = self._background(img.shape[1], img.shape[0])
        elif self.name == "neon-aura":
            return self._aura(img, m)
        elif self.name == "power-aura":
            return hero_effects.power_aura(img, m)
        else:  # invisible / ghost
            if self._plate is None or self._plate.shape != img.shape:
                return _label(img, "Press C, then step out of view for 3 s to capture the empty room")
            if self.name == "ghost":
                m = m * 0.65  # keep you 35% visible
            # swap: where the person is, show the empty room
            return _blend(self._plate, img, m)
        return _blend(img, bg, m)

    def _aura(self, img: np.ndarray, m: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        hue = int((time.monotonic() * 40) % 180)
        color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        # glow is computed at quarter size, then scaled up (cheap and smooth)
        sw, sh = w // 4, h // 4
        mb = (cv2.resize(m, (sw, sh)) > 0.5).astype(np.uint8) * 255
        edge = cv2.morphologyEx(mb, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        glow = cv2.GaussianBlur(edge, (0, 0), sw / 90)
        glow = cv2.resize(cv2.multiply(glow, 3), (w, h), interpolation=cv2.INTER_LINEAR)
        dark = cv2.multiply(img, (0.25, 0.25, 0.25, 0))
        out = _blend(img, dark, m)
        glow_bgr = cv2.merge([cv2.multiply(glow, float(c) / 255.0) for c in color])
        return cv2.add(out, glow_bgr)

    def _background(self, w: int, h: int) -> np.ndarray:
        key = (w, h)
        if self._bg_cache and self._bg_cache[0] == key:
            return self._bg_cache[1]
        if self._bg_image is not None:
            bh, bw = self._bg_image.shape[:2]
            s = max(w / bw, h / bh)
            r = cv2.resize(self._bg_image, (int(bw * s) + 1, int(bh * s) + 1))
            y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
            bg = r[y:y + h, x:x + w].copy()
        else:
            bg = _studio_background(w, h)
        self._bg_cache = (key, bg)
        return bg

    # ----- face effects -----

    def _face_effect(self, img: np.ndarray, faces: np.ndarray) -> np.ndarray:
        if len(faces) == 0:
            return img
        out = img.copy()
        for f in faces:
            x, y, fw, fh = f[:4]
            reye, leye = (f[4], f[5]), (f[6], f[7])
            eye_dist = math.hypot(leye[0] - reye[0], leye[1] - reye[1])
            if self.name == "face-pixel":
                _pixelate(out, int(x - fw * 0.1), int(y - fh * 0.15), int(fw * 1.2), int(fh * 1.3))
            elif self.name == "big-eyes":
                r = eye_dist * 0.55
                for e in (reye, leye):
                    _bulge(out, e[0], e[1], r, 0.55)
            elif self.name == "shades":
                _draw_shades(out, reye, leye, eye_dist)
        return out

    # ----- art -----

    def _art(self, img: np.ndarray) -> np.ndarray:
        key = self.name[4:]
        if not self.models.ensure(key):
            return _label(img, self.models.status(key))
        if self._style is None or self._style_key != key:
            if self._style is not None:
                self._style.stop()
            self._style = StyleWorker(self.models.path(key))
            self._style_key = key
        self._style.submit(img)
        styled = self._style.latest()
        if styled is None:
            return _label(img, "Starting AI painter...")
        return cv2.resize(styled, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------
# Plain effects (no AI)
# --------------------------------------------------------------------------

def _cartoon(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
    for _ in range(2):
        small = cv2.bilateralFilter(small, 5, 50, 50)
    small = cv2.LUT(small, _POSTER_LUT)                   # poster colours
    color = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    half = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(half, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 4)
    edges = cv2.resize(edges, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(color, color, mask=edges)


_POSTER_LUT = ((np.arange(256) // 40) * 40 + 15).clip(0, 255).astype(np.uint8)


def _sketch(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (0, 0), 8)
    sketch = cv2.divide(gray, 255 - blur, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def _thermal(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(cv2.equalizeHist(gray), (0, 0), 3)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


_NV_CACHE: dict = {}


def _nightvision(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if _NV_CACHE.get("size") != (w, h):
        kx, ky = cv2.getGaussianKernel(w, w * 0.45), cv2.getGaussianKernel(h, h * 0.45)
        v = ky @ kx.T
        v = (v / v.max()).astype(np.float32)
        scan = np.ones((h, 1), np.float32)
        scan[::3] = 0.75
        _NV_CACHE.update(size=(w, h), mask=v * scan)
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    noise = np.random.randint(-25, 25, (h // 2, w // 2), dtype=np.int16).astype(np.float32)
    gray = gray + cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)
    gray = np.clip(gray * _NV_CACHE["mask"], 0, 255)
    out = np.zeros((h, w, 3), np.uint8)
    out[:, :, 1] = gray.astype(np.uint8)
    out[:, :, 0] = (gray * 0.25).astype(np.uint8)
    out[:, :, 2] = (gray * 0.15).astype(np.uint8)
    return out


def _glitch(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    rng = np.random.default_rng()
    shift = int(w * 0.008) + int(rng.integers(0, max(2, w // 120)))
    b, g, r = cv2.split(img)
    out = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
    if rng.random() < 0.5:  # random torn slices
        for _ in range(int(rng.integers(1, 6))):
            y = int(rng.integers(0, h - 10))
            hh = int(rng.integers(4, max(5, h // 12)))
            out[y:y + hh] = np.roll(out[y:y + hh], int(rng.integers(-w // 10, w // 10)), axis=1)
    return out


def _neon_edges(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 130)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    hue = ((np.arange(w, dtype=np.float32) / w * 180 + time.monotonic() * 30) % 180).astype(np.uint8)
    hsv = np.zeros((h, w, 3), np.uint8)
    hsv[:, :, 0] = hue[None, :]
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = edges
    sharp = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    glow = cv2.GaussianBlur(sharp, (0, 0), 6)
    return cv2.add(sharp, cv2.add(glow, glow))


def _pixel(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (96, max(1, int(96 * h / w))), interpolation=cv2.INTER_AREA)
    small = (small // 48) * 48 + 15
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


_PLAIN = {
    "cartoon": _cartoon,
    "sketch": _sketch,
    "thermal": _thermal,
    "nightvision": _nightvision,
    "glitch": _glitch,
    "neon-edges": _neon_edges,
    "pixel": _pixel,
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _blend(fg: np.ndarray, bg: np.ndarray, m: np.ndarray) -> np.ndarray:
    """fg where m=1, bg where m=0 (m: float32 single channel, 0..1)."""
    m = m.astype(np.float32, copy=False)
    return cv2.blendLinear(fg, bg, m, 1.0 - m)


def _label(img: np.ndarray, text: str, big: bool = False) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    scale = (w / 1280) * (1.1 if big else 0.7)
    thick = max(1, int(scale * 2.5))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = (w - tw) // 2 if big else 16, h // 2 if big else h - 20
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def _studio_background(w: int, h: int) -> np.ndarray:
    """Built-in background: dark blue gradient with soft bokeh lights."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    bg = np.zeros((h, w, 3), np.float32)
    bg[:, :, 0] = 90 + 90 * (1 - y) * (0.6 + 0.4 * x)
    bg[:, :, 1] = 30 + 50 * (1 - y)
    bg[:, :, 2] = 40 + 80 * x * y
    rng = np.random.default_rng(7)
    lights = np.zeros((h, w, 3), np.float32)
    for _ in range(28):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(w // 40, w // 12))
        col = [float(c) for c in rng.integers(80, 255, 3)]
        cv2.circle(lights, (cx, cy), r, col, -1, cv2.LINE_AA)
    lights = cv2.GaussianBlur(lights, (0, 0), w / 120)
    return np.clip(bg + lights * 0.35, 0, 255).astype(np.uint8)


def _pixelate(img: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    roi = img[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(1, (x1 - x0) // 16), max(1, (y1 - y0) // 16)), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def _bulge(img: np.ndarray, cx: float, cy: float, r: float, strength: float) -> None:
    """Magnify a circle in place (for the big-eyes effect)."""
    H, W = img.shape[:2]
    r = int(max(4, r))
    x0, y0 = int(cx) - r, int(cy) - r
    x1, y1 = int(cx) + r, int(cy) + r
    if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    d = np.sqrt(dx * dx + dy * dy) / r
    k = np.where(d < 1.0, 1.0 - strength * (1.0 - d * d), 1.0).astype(np.float32)
    mapx = cx + dx * k
    mapy = cy + dy * k
    src = img.copy()
    img[y0:y1, x0:x1] = cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _draw_shades(img: np.ndarray, reye, leye, dist: float) -> None:
    (rx, ry), (lx, ly) = reye, leye
    angle = math.degrees(math.atan2(ly - ry, lx - rx))
    ax, ay = int(dist * 0.42), int(dist * 0.30)
    for (ex, ey) in (reye, leye):
        c = (int(ex), int(ey + dist * 0.05))
        cv2.ellipse(img, c, (ax, ay), angle, 0, 360, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.ellipse(img, c, (ax, ay), angle, 0, 360, (40, 40, 40), max(2, int(dist * 0.04)), cv2.LINE_AA)
        # shine
        sx, sy = int(c[0] - ax * 0.35), int(c[1] - ay * 0.35)
        cv2.ellipse(img, (sx, sy), (max(1, ax // 4), max(1, ay // 6)), angle - 25, 0, 360, (200, 200, 200), -1, cv2.LINE_AA)
    cv2.line(img, (int(rx + ax * 0.9), int(ry)), (int(lx - ax * 0.9), int(ly)), (15, 15, 15),
             max(2, int(dist * 0.07)), cv2.LINE_AA)
