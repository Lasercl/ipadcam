"""Hand tracking with the MediaPipe Hand Landmarker models (Apache-2.0),
run with LiteRT, plus a "finger gun" gesture detector.

Pipeline (like MediaPipe):
  1. palm detector (192x192, 2016 SSD anchors) finds a hand when none is tracked
  2. the hand is cropped upright (wrist -> middle finger points up) and the
     landmark model (224x224) gives 21 points per hand
  3. next frame, the crop comes from the previous landmarks (no detector)

Landmarks: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
(MCP, PIP, DIP, TIP per finger).
"""

from __future__ import annotations

import math
import zipfile

import cv2
import numpy as np


def _anchors() -> np.ndarray:
    """SSD anchors of the palm detector: strides 8,16,16,16 on 192x192,
    2 anchors per cell per layer, fixed size -> 2016 centres."""
    out = []
    for stride, per_cell in ((8, 2), (16, 6)):
        n = 192 // stride
        for y in range(n):
            for x in range(n):
                out += [((x + 0.5) / n, (y + 0.5) / n)] * per_cell
    return np.float32(out)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class HandTracker:
    DET = 192
    LM = 224

    def __init__(self, task_path: str) -> None:
        from ai_edge_litert.interpreter import Interpreter  # optional dependency

        with zipfile.ZipFile(task_path) as z:
            det = z.read("hand_detector.tflite")
            lm = z.read("hand_landmarks_detector.tflite")
        self.det = Interpreter(model_content=det, num_threads=2)
        self.det.allocate_tensors()
        self.lm = Interpreter(model_content=lm, num_threads=2)
        self.lm.allocate_tensors()
        self.det_in = self.det.get_input_details()[0]["index"]
        outs = {tuple(d["shape"]): d["index"] for d in self.det.get_output_details()}
        self.det_box, self.det_score = outs[(1, 2016, 18)], outs[(1, 2016, 1)]
        self.lm_in = self.lm.get_input_details()[0]["index"]
        by_name = {d["name"]: d["index"] for d in self.lm.get_output_details()}
        self.lm_xyz = by_name["Identity"]          # 21 x (x, y, z) in crop pixels
        self.lm_flag = by_name.get("Identity_1")   # hand presence
        self.lm_world = by_name.get("Identity_3")  # 21 x 3 in metres (real hand shape)
        self.lm_hand = by_name.get("Identity_2")   # which hand (left/right score)
        self.anchors = _anchors()
        self.prev: np.ndarray | None = None       # 21 x 3 landmarks in image pixels
        self.world: np.ndarray | None = None      # 21 x 3 metres, x right / y down / z away
        self.handedness = 1.0                     # model's left/right score (decides the palm side)
        self.misses = 0
        self.held = 0
        self.last_roi = None
        self.view = 0
        self.last_flag = 0.0                             # which view the palm detector looks at next

    # ---------------------------------------------------------------- detect

    def _detect_palm(self, full: np.ndarray):
        """Best palm as (centre, size, angle) in image pixels, or None.
        Takes turns: the whole frame, then a left and a right square crop
        (a small / far-away hand looks ~1.8x bigger in a crop)."""
        H, W = full.shape[:2]
        views = [(0, 0, W, H)]
        if W > H * 1.2:
            views += [(0, 0, H, H), (W - H, 0, H, H)]
        vx, vy, vw, vh = views[self.view % len(views)]
        self.view += 1
        img = full[vy:vy + vh, vx:vx + vw]
        h, w = img.shape[:2]
        s = self.DET / max(h, w)                              # letterbox into 192x192
        nw, nh = int(w * s), int(h * s)
        pad_x, pad_y = (self.DET - nw) // 2, (self.DET - nh) // 2
        canvas = np.zeros((self.DET, self.DET, 3), np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.det.set_tensor(self.det_in, x[None])
        self.det.invoke()
        raw = self.det.get_tensor(self.det_box)[0]
        score = _sigmoid(self.det.get_tensor(self.det_score)[0, :, 0])
        i = int(np.argmax(score))
        if score[i] < 0.5:
            return None
        r, a = raw[i], self.anchors[i]
        cx, cy = r[0] / self.DET + a[0], r[1] / self.DET + a[1]
        bw, bh = r[2] / self.DET, r[3] / self.DET
        wrist = np.float32([r[4] / self.DET + a[0], r[5] / self.DET + a[1]])
        middle = np.float32([r[8] / self.DET + a[0], r[9] / self.DET + a[1]])

        def to_img(p):
            return np.float32([(p[0] * self.DET - pad_x) / s + vx, (p[1] * self.DET - pad_y) / s + vy])

        c, wr, mid = to_img((cx, cy)), to_img(wrist), to_img(middle)
        size = max(bw, bh) * self.DET / s
        angle = math.atan2(mid[1] - wr[1], mid[0] - wr[0]) + math.pi / 2   # make the hand point up
        # MediaPipe: shift the box towards the fingers, then enlarge 2.6x
        up = np.float32([math.sin(angle), -math.cos(angle)])
        c = c + up * (0.5 * size)
        return c, size * 2.6, angle

    def _roi_from_landmarks(self, lm: np.ndarray):
        """Next frame's crop, built from the PALM (wrist + finger bases) the same
        way as from a palm detection. Using the palm - not every landmark - keeps
        the crop from creeping along with small errors at the wrist/fingertips."""
        palm = lm[[0, 5, 9, 13, 17], :2]
        angle = math.atan2(lm[9, 1] - lm[0, 1], lm[9, 0] - lm[0, 0]) + math.pi / 2
        ca, sa = math.cos(-angle), math.sin(-angle)
        rot = palm @ np.float32([[ca, sa], [-sa, ca]])        # turn so the hand points up
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        size = float(max(hi - lo))
        c = ((lo + hi) / 2) @ np.float32([[ca, -sa], [sa, ca]])
        up = np.float32([math.sin(angle), -math.cos(angle)])
        c = c + up * (self.ROI_SHIFT * size)                  # towards the fingers
        roi = (c, size * 2.6, angle)
        # sticky crop: while the hand barely moves, keep the previous crop so
        # small estimation errors can't add up and make the crop creep away
        if self.last_roi is not None:
            pc, psize, pang = self.last_roi
            if (float(np.linalg.norm(c - pc)) < 0.08 * psize and abs(roi[1] / psize - 1) < 0.12
                    and abs(math.atan2(math.sin(angle - pang), math.cos(angle - pang))) < math.radians(10)):
                return self.last_roi
        self.last_roi = roi
        return roi

    # --------------------------------------------------------------- landmarks

    def _landmarks(self, img: np.ndarray, roi):
        c, size, angle = roi
        s = self.LM / max(1.0, size)
        ca, sa = math.cos(-angle), math.sin(-angle)
        m = np.float32([[s * ca, -s * sa, self.LM / 2 - s * (ca * c[0] - sa * c[1])],
                        [s * sa, s * ca, self.LM / 2 - s * (sa * c[0] + ca * c[1])]])
        crop = cv2.warpAffine(img, m, (self.LM, self.LM), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.lm.set_tensor(self.lm_in, x[None])
        self.lm.invoke()
        lm = self.lm.get_tensor(self.lm_xyz).reshape(21, 3).copy()
        flag = float(self.lm.get_tensor(self.lm_flag).ravel()[0]) if self.lm_flag is not None else 1.0
        if flag < 0 or flag > 1:
            flag = float(_sigmoid(flag))
        self.last_flag = flag
        inv = cv2.invertAffineTransform(m)
        lm[:, :2] = cv2.transform(lm[None, :, :2], inv)[0]
        lm[:, 2] /= s
        world = None
        if self.lm_world is not None:
            world = self.lm.get_tensor(self.lm_world).reshape(21, 3).copy()
            # the crop was turned upright: turn x/y back to the camera's view
            ca, sa = math.cos(angle), math.sin(angle)
            x, y = world[:, 0].copy(), world[:, 1].copy()
            world[:, 0], world[:, 1] = ca * x - sa * y, sa * x + ca * y
        self._last_world = world
        self._last_hand = float(self.lm.get_tensor(self.lm_hand).ravel()[0]) if self.lm_hand is not None else 1.0
        return lm, flag

    HOLD_FRAMES = 4      # keep a tracked hand this many frames when the model hesitates
    ROI_SHIFT = 0.3      # crop centre: this many palm-sizes from the palm towards the fingers

    def track(self, img: np.ndarray) -> np.ndarray | None:
        """21 x 3 landmarks (image pixels) of one hand, or None."""
        lm = None
        if self.prev is not None:
            lm, flag = self._landmarks(img, self._roi_from_landmarks(self.prev))
            # a hand we are already following may look unsure for a moment
            # (fingers hiding each other when pointing at the camera)
            if flag < 0.25:
                lm = None
        if lm is None and self.prev is not None and self.held < self.HOLD_FRAMES:
            self.held += 1                  # hold the last position, keep trying from there
            return self.prev
        if lm is None:
            # no hand yet: look for one every 2nd frame (the palm detector is the slow part)
            self.misses += 1
            self.prev = self.world = None
            self.last_roi = None
            if self.misses % 2 != 1:
                return None
            roi = self._detect_palm(img)
            if roi is not None:
                lm, flag = self._landmarks(img, roi)
                if flag < 0.4:
                    lm = None
        if lm is None:
            return None
        self.world = self._last_world
        self.handedness = self._last_hand
        self.misses = 0
        self.held = 0
        if self.prev is not None:                              # light smoothing
            hand = max(1.0, float(np.linalg.norm(lm[0, :2] - lm[9, :2])))
            move = float(np.abs(lm[:, :2] - self.prev[:, :2]).mean()) / hand
            if move < 0.03:
                lm = self.prev * 0.4 + lm * 0.6
        self.prev = lm
        return lm


# ----------------------------------------------------------------- gestures

def _extended(lm: np.ndarray, mcp: int, pip: int, tip: int) -> bool:
    """Finger straight: tip clearly further from the wrist than the PIP joint,
    and the finger roughly in a line."""
    w = lm[0, :2]
    d_tip = np.linalg.norm(lm[tip, :2] - w)
    d_pip = np.linalg.norm(lm[pip, :2] - w)
    a, b = lm[pip, :2] - lm[mcp, :2], lm[tip, :2] - lm[pip, :2]
    straight = float(np.dot(a, b)) / max(1e-6, float(np.linalg.norm(a) * np.linalg.norm(b)))
    return d_tip > d_pip * 1.15 and straight > 0.6


def _curled(lm: np.ndarray, mcp: int, pip: int, tip: int) -> bool:
    w = lm[0, :2]
    return np.linalg.norm(lm[tip, :2] - w) < np.linalg.norm(lm[pip, :2] - w) * 1.05


def finger_gun(lm: np.ndarray):
    """Returns (is_gun, thumb_up, fingertip_xy, direction) for 21 landmarks.
    Gun = index finger straight, middle/ring/pinky folded.
    thumb_up = thumb sticking out (the "hammer" is cocked)."""
    index = _extended(lm, 5, 6, 8)
    others = _curled(lm, 9, 10, 12) and _curled(lm, 13, 14, 16) and _curled(lm, 17, 18, 20)
    hand = max(1.0, float(np.linalg.norm(lm[0, :2] - lm[5, :2])))
    thumb_up = float(np.linalg.norm(lm[4, :2] - lm[5, :2])) > hand * 0.55
    d = lm[8, :2] - lm[5, :2]
    d = d / max(1e-6, float(np.linalg.norm(d)))
    return index and others, thumb_up, lm[8, :2].astype(np.float32), d.astype(np.float32)


# ------------------------------------------------------------- 3D gestures

THUMB_UP = 0.45      # thumb counts as lifted above this ...
THUMB_DOWN = 0.33    # ... and as folded again below this (gap = no flicker)

def _cos(a, b) -> float:
    return float(np.dot(a, b)) / max(1e-9, float(np.linalg.norm(a) * np.linalg.norm(b)))


def finger_gun_3d(lm: np.ndarray, world: np.ndarray | None):
    """Finger gun read from the real 3D hand shape, so it also works when you
    point at the camera or away from it (where the finger looks short in 2D).

    Returns dict: gun, thumb_up, tip (image xy), dir2d (image direction),
    dir3d (x right, y down, z away from camera) and facing:
    'side' | 'camera' (pointing at the viewer) | 'away' (into the room)."""
    if world is None:
        gun, thumb_up, tip, d = finger_gun(lm)
        return {"gun": gun, "thumb_up": thumb_up, "thumb": 0.6 if thumb_up else 0.2, "tip": tip, "dir2d": d,
                "dir3d": np.float32([d[0], d[1], 0]), "facing": "side"}
    w = world
    wrist = w[0]

    def straight(m, p, dd, t):
        return _cos(w[p] - w[m], w[dd] - w[p]) > 0.75 and _cos(w[dd] - w[p], w[t] - w[dd]) > 0.75

    def folded(m, p, t):
        return np.linalg.norm(w[t] - wrist) < np.linalg.norm(w[p] - wrist) * 1.05

    # index straight: joints in a line, or tip nearly as far from the base as
    # the finger is long (more robust when the finger points at the camera)
    length = sum(float(np.linalg.norm(w[b] - w[a])) for a, b in ((5, 6), (6, 7), (7, 8)))
    reach = float(np.linalg.norm(w[8] - w[5])) / max(1e-6, length)
    index = straight(5, 6, 7, 8) or reach > 0.88
    fingers = ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    folds = [folded(m, p, t) for m, p, _, t in fingers]

    def extended(m, p, dd, t):
        length_f = sum(float(np.linalg.norm(w[b] - w[a])) for a, b in ((m, p), (p, dd), (dd, t)))
        return straight(m, p, dd, t) or float(np.linalg.norm(w[t] - w[m])) / max(1e-6, length_f) > 0.88

    # fingers hidden behind the index (pointing at the camera) are guessed
    # badly: with a clearly straight index, 2 of 3 folded is enough - as long
    # as the third one is not clearly straight either (that would be a "peace")
    unsure_ok = all(f or not extended(*fingers[i]) for i, f in enumerate(folds))
    others = all(folds) or (reach > 0.92 and sum(folds) >= 2 and unsure_ok)
    palm = max(1e-6, float(np.linalg.norm(w[0] - w[5])))
    # thumb openness: how far the thumb tip is from the index base/joint and the
    # middle finger (folded over the fingers ~0.25, lifted ~0.6) - in 3D, so it
    # doesn't matter which way the hand is turned
    thumb = min(float(np.linalg.norm(w[4] - w[k])) for k in (5, 6, 10)) / palm
    thumb_up = thumb > THUMB_UP

    d3 = w[8] - w[5]
    d3 = (d3 / max(1e-9, float(np.linalg.norm(d3)))).astype(np.float32)
    d2 = lm[8, :2] - lm[5, :2]
    n2 = float(np.linalg.norm(d2))
    d2 = (d2 / max(1e-6, n2)).astype(np.float32)
    if np.hypot(d3[0], d3[1]) > 0.2:                 # use the 3D direction's on-screen part
        d2 = np.float32([d3[0], d3[1]]) / float(np.hypot(d3[0], d3[1]))
    # how short the finger looks on screen compared with the palm (foreshortening)
    palm2 = max(1e-6, float(np.linalg.norm(lm[0, :2] - lm[9, :2])))
    finger3 = float(np.linalg.norm(w[8] - w[5])) / max(1e-6, float(np.linalg.norm(w[0] - w[9])))
    short = (n2 / palm2) / max(1e-6, finger3)          # ~1 = in the picture plane, small = along z
    facing = "side"
    if short < 0.6 and d3[2] < -0.85:
        facing = "camera"
    elif short < 0.6 and d3[2] > 0.3:
        facing = "away"
    return {"gun": bool(index and others), "thumb_up": bool(thumb_up), "thumb": thumb,
            "tip": lm[8, :2].astype(np.float32), "dir2d": d2, "dir3d": d3, "facing": facing,
            "debug": {"index": bool(index), "reach": round(reach, 2), "folds": folds,
                      "short": round(short, 2), "z": round(float(d3[2]), 2),
                      "hand_px": int(np.linalg.norm(lm[0, :2] - lm[9, :2]))}}


def palm_normal(world: np.ndarray, handedness: float) -> np.ndarray:
    """Unit vector straight out of the palm (the side you'd catch a ball with),
    x right / y down / z away from the camera. The cross product's sign flips
    between left and right hands, so the model's handedness score decides it
    (calibrated on photos with the palm or the back towards the camera)."""
    n = np.cross(world[5] - world[0], world[17] - world[0])
    n = n / max(1e-9, float(np.linalg.norm(n)))
    return (n if handedness > 0.5 else -n).astype(np.float32)
