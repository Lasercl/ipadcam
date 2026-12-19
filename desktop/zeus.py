"""Zeus power: make a finger gun with your thumb folded and lightning
charges at your fingertip; lift your thumb and it shoots where you point,
striking the first object in its path (sparks, flash, screen shake and a
glowing scorch mark). The longer you charge, the stronger the bolt.

With the hand model (MediaPipe Hand Landmarker) the finger-gun gesture is
used. Without it, a fast hand throw is the fallback trigger:

No hand model is needed: a throw is detected as a compact patch of fast
motion (frame differencing) whose centre races across the picture; the face
area is ignored, so turning your head doesn't fire. The bolt is released at
the peak of the throw.
It works on top of any other effect (hotkey Z, or --zeus).
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np


def crack_lines(rng, xy, w, power):
    """Broken-glass cracks: almost-straight rays from the impact point with
    short side branches, broken rings between them, and a shattered centre."""
    lines = []
    n = int(9 + 6 * power)
    size = w * (0.16 + 0.12 * power)
    for i in range(n):
        ang = (i + rng.random() * 0.7) / n * 2 * math.pi
        length = size * rng.uniform(0.5, 1.2)
        pts = [xy.copy()]
        a, r = ang, 0.0
        while r < length:                                 # straight pieces, small kinks
            r += length * rng.uniform(0.15, 0.3)
            a += rng.normal(0, 0.05)
            pts.append(xy + np.float32([math.cos(a), math.sin(a)]) * r)
            if rng.random() < 0.35:                        # a short branch
                ba = a + rng.choice([-1, 1]) * rng.uniform(0.35, 0.8)
                p0 = pts[-1]
                lines.append(np.float32([p0, p0 + np.float32([math.cos(ba), math.sin(ba)]) * length * rng.uniform(0.1, 0.25)]))
        lines.append(np.float32(pts))
    for ring in (0.22, 0.45, 0.7):                         # broken rings between the rays
        r = size * ring
        for i in range(n):
            if rng.random() < 0.5:
                a0 = (i + rng.uniform(0, 0.3)) / n * 2 * math.pi
                a1 = (i + rng.uniform(0.7, 1.0)) / n * 2 * math.pi
                arc = [xy + np.float32([math.cos(t), math.sin(t)]) * r * rng.uniform(0.97, 1.03)
                       for t in (a0, (a0 + a1) / 2, a1)]
                lines.append(np.float32(arc))
    for _ in range(int(14 + 10 * power)):                  # shattered centre
        p0 = xy + rng.normal(0, size * 0.05, 2).astype(np.float32)
        a = rng.random() * 2 * math.pi
        lines.append(np.float32([p0, p0 + np.float32([math.cos(a), math.sin(a)]) * size * rng.uniform(0.03, 0.09)]))
    return lines



UNSET = object()     # "hand not read yet" (ZeusPower then reads it itself)


class ZeusPower:
    W = 320                      # analysis width (optical flow)
    THROW_SPEED = 1.0            # frame-widths per second that counts as a throw
    COOLDOWN = 0.7               # seconds between bolts
    BOLT_TIME = 0.45             # how long a bolt stays visible

    FULL_CHARGE = 1.2            # seconds of charging for a full-power bolt

    def __init__(self, log=print, hand_path: str | None = None, debug_path: str | None = None) -> None:
        self.log = log
        self.debug = open(debug_path, "a", encoding="utf-8") if debug_path else None
        if self.debug:
            self.debug.write("\n# time  tracked presence | gun index reach folds(mid,ring,pinky) thumb"
                             " | facing z short hand_px | gun_on charging\n")
        self.hand = None
        self.hand_failed = False
        if hand_path:
            self.attach_hand(hand_path)
        self.gun_since = None       # when the finger gun appeared
        self.thumb_is_up = False
        self.gun_score = 0          # debounce counter for the finger-gun pose
        self.gun_on = False
        self.last_tip = self.last_dir = None
        self.charge = None          # fingertip while aiming (for the charging sparks)
        self.prev: np.ndarray | None = None
        self.prev_t = 0.0
        self.rng = np.random.default_rng()
        self.peak = None            # (speed, hand_xy, dir) while a throw is going on
        self.prev_c = None          # centre of the moving area in the previous frame
        self.prev_d = None          # its direction
        self.fast_frames = 0        # how many frames in a row it has been fast
        self.hand_region = None     # moving-hand pixels (skipped when aiming)
        self.last_fire = 0.0
        self.bolts: list[dict] = []
        self.scorches: list[dict] = []
        self.sparks = np.zeros((0, 7), np.float32)   # x y vx vy life size hue
        self.shake_until = 0.0
        self.shake_power = 0.0
        self.cracks: list[dict] = []      # cracked-screen marks (bolt fired at the camera)

    # ------------------------------------------------------------------ input

    def update(self, img: np.ndarray, face_box=None, source: np.ndarray | None = None,
               hand_lm=UNSET) -> np.ndarray:
        """Draw all lightning onto a copy of `img`.
        `source` is the clean camera picture the hand is read from (default:
        `img`). Pass it when `img` already has another effect on it, so e.g.
        the supervillain's own lightning doesn't confuse the hand tracker.
        `face_box` = (x0, y0, x1, y1) in image pixels, ignored for throws.
        `hand_lm`: hand landmarks already read from `source` (e.g. on another
        thread at the same time as the other effect); None = no hand."""
        now = time.monotonic()
        src = img if source is None or source.shape != img.shape else source
        h, w = img.shape[:2]
        s = self.W / w
        small = cv2.resize(src, (self.W, max(16, int(h * s))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.hand is not None:
            self._gun(src, small, s, w, h, now, hand_lm)
        elif self.prev is not None and self.prev.shape == gray.shape:
            dt = max(1 / 120, min(0.2, now - self.prev_t))
            self._detect(gray, small, dt, s, face_box, w, h, now)
        self.prev, self.prev_t = gray, now
        return self._draw(img, now)

    def _detect(self, gray, small, dt, s, face_box, w, h, now) -> None:
        # Fast motion shows up as a blob of changed pixels between frames.
        # (Optical flow can't follow a hand that jumps 20-30 px per frame;
        # frame differencing gets *clearer* the faster you move.)
        diff = cv2.absdiff(cv2.GaussianBlur(gray, (3, 3), 0), cv2.GaussianBlur(self.prev, (3, 3), 0))
        moving = (diff > 16).astype(np.uint8)
        if face_box is not None:
            x0, y0, x1, y1 = face_box
            cx, cy = (x0 + x1) / 2 * s, (y0 + y1) / 2 * s
            hw, hh = (x1 - x0) * s * 0.9, (y1 - y0) * s * 0.9
            moving[max(0, int(cy - hh)):int(cy + hh), max(0, int(cx - hw)):int(cx + hw)] = 0
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        moving = cv2.dilate(moving, np.ones((5, 5), np.uint8))       # join the pieces of a hand
        total = int(moving.sum())
        hand = None
        blob = None
        if total > moving.size * 0.002:
            n, labels, stats, cents = cv2.connectedComponentsWithStats(moving, connectivity=8)
            if n > 1:
                order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
                i = int(order[0])
                area = int(stats[i, cv2.CC_STAT_AREA])
                region = labels == i
                if len(order) > 1:
                    # a very fast hand leaves two separate patches (where it was
                    # and where it is now): treat a similar-sized pair as one
                    j = int(order[1])
                    area2 = int(stats[j, cv2.CC_STAT_AREA])
                    if area2 > area * 0.4 and area + area2 > total * 0.7:
                        region = region | (labels == j)
                        area += area2
                # one compact moving thing (a hand / arm), not motion all over the picture
                if area > total * 0.6 and area < moving.size * 0.15:
                    ys_, xs_ = np.nonzero(region)
                    blob = (np.float32([xs_.mean(), ys_.mean()]), region)
        if blob is not None:
            c, region = blob
            if self.prev_c is not None:
                v = (c - self.prev_c) / (self.W * dt)               # frame-widths per second
                speed = float(np.linalg.norm(v))
                d = v / max(1e-6, speed)
                same_way = self.prev_d is not None and float(np.dot(d, self.prev_d)) > 0.8
                if speed > self.THROW_SPEED:
                    self.fast_frames = self.fast_frames + 1 if same_way else 1
                    self.prev_d = d
                    if self.fast_frames >= 2:                       # fast in one direction for 2+ frames
                        ys, xs = np.nonzero(region)
                        lead = int(np.argmax(xs * d[0] + ys * d[1]))   # front of the moving hand
                        hand = (np.float32([xs[lead], ys[lead]]) / s, d.astype(np.float32), speed)
                        self.hand_region = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8))
                else:
                    self.fast_frames, self.prev_d = 0, None
            self.prev_c = c
        else:
            self.prev_c, self.prev_d, self.fast_frames = None, None, 0
        if hand is not None:
            xy, d, v = hand
            if self.peak is None or v >= self.peak[0]:
                self.peak = (v, xy, d)
            elif v < self.peak[0] * 0.75:                 # slowing down: the throw is released
                self._fire(*self.peak, small, s, w, h, now)
        elif self.peak is not None:                       # motion stopped: release
            self._fire(*self.peak, small, s, w, h, now)

    def attach_hand(self, path: str) -> None:
        try:
            import hand_tracker
            self.hand = hand_tracker.HandTracker(path)
            self.log("Zeus: finger gun with thumb folded = charge, lift your thumb = SHOOT!")
        except Exception as e:              # missing runtime / model: keep the throw trigger
            self.hand_failed = True
            self.log(f"Finger-gun tracking unavailable ({e}); throw your hand fast instead.")

    def _gun(self, img, small, s, w, h, now, hand_lm=UNSET) -> None:
        """Finger gun with the thumb folded = charging (lightning gathers at the
        fingertip, growing the longer you charge). Lift the thumb = FIRE."""
        import hand_tracker
        lm = self.hand.track(img) if hand_lm is UNSET else hand_lm
        self.charge = None
        g = hand_tracker.finger_gun_3d(lm, self.hand.world) if lm is not None else None
        if self.debug:
            if g is None:
                self.debug.write(f"{now:.2f} lost   {self.hand.last_flag:.2f}" + "\n")
            else:
                dbg = g.get("debug", {})
                self.debug.write(f"{now:.2f} hand   {self.hand.last_flag:.2f} | gun={g['gun']:d} index={dbg.get('index', 0):d} "
                                 f"reach={dbg.get('reach')} folds={[int(f) for f in dbg.get('folds', [])]} thumb={g['thumb']:.2f} "
                                 f"| {g['facing']} z={dbg.get('z')} short={dbg.get('short')} hand_px={dbg.get('hand_px')} "
                                 f"| on={self.gun_on:d} charging={self.gun_since is not None:d}" + "\n")
            self.debug.flush()
        # debounce: the gun switches on after 2 sure frames and only switches
        # off after several frames without it (no flicker when unsure)
        self.gun_score = min(8, self.gun_score + 1) if (g is not None and g["gun"]) else max(0, self.gun_score - 1)
        if self.gun_score >= 2:
            self.gun_on = True
        elif self.gun_score == 0:
            self.gun_on = False
        if not self.gun_on:
            self.gun_since = None
            self.thumb_is_up = False
            return
        if g is None or lm is None:          # unsure this frame: keep the charge going
            if self.gun_since is not None and self.last_tip is not None:
                self.charge = (self.last_tip, self.last_dir, min(1.0, (now - self.gun_since) / self.FULL_CHARGE))
            return
        tip, d = g["tip"], g["dir2d"]
        self.last_tip, self.last_dir = tip, d
        # thumb with hysteresis: lifts above THUMB_UP, folds below THUMB_DOWN
        if self.thumb_is_up and g["thumb"] < hand_tracker.THUMB_DOWN:
            self.thumb_is_up = False
        elif not self.thumb_is_up and g["thumb"] > hand_tracker.THUMB_UP:
            self.thumb_is_up = True
        thumb_up = self.thumb_is_up
        # skip your own hand when looking for the target
        hull = cv2.convexHull((lm[:, :2] * s).astype(np.int32))
        region = np.zeros(small.shape[:2], np.uint8)
        cv2.fillConvexPoly(region, hull, 1)
        self.hand_region = cv2.dilate(region, np.ones((5, 5), np.uint8))
        if not thumb_up:                                    # charging
            if self.gun_since is None:
                self.gun_since = now
            self.charge = (tip, d, min(1.0, (now - self.gun_since) / self.FULL_CHARGE))
        elif self.gun_since is not None and g["gun"]:       # thumb lifted, pose still a gun: FIRE
            power = min(1.0, (now - self.gun_since) / self.FULL_CHARGE)
            self.gun_since = None
            if power > 0.1 and now - self.last_fire > 0.3:
                self._fire(power, tip, d, small, s, w, h, now, facing=g["facing"], d3=g["dir3d"])

    def _fire(self, v, xy, d, small, s, w, h, now, facing: str = "side", d3=None) -> None:
        self.peak = None
        if now - self.last_fire < self.COOLDOWN:
            return
        self.last_fire = now
        power = float(np.clip(v, 0.3, 1.0)) if self.hand is not None else 1.0
        seed = int(self.rng.integers(1 << 30))
        if facing == "camera":
            # pointing at the viewer: the bolt hits the screen itself
            self.bolts.append({"start": xy.copy(), "end": xy.copy(), "t0": now, "power": power,
                               "seed": seed, "kind": "camera"})
            self.cracks.append({"xy": xy.copy(), "t0": now, "lines": self._crack_lines(xy, w, power)})
            self._burst(xy, w, power * 1.3)
            self.shake_until, self.shake_power = now + 0.3, 1.0 + power
            return
        if facing == "away":
            # pointing into the room: the bolt shrinks into the distance
            depth = float(abs(d3[2])) if d3 is not None else 0.8
            reach = w * (0.12 + 0.3 * (1.0 - depth))
            end = np.float32([np.clip(xy[0] + d[0] * reach, 0, w - 1), np.clip(xy[1] + d[1] * reach, 0, h - 1)])
            self.bolts.append({"start": xy.copy(), "end": end, "t0": now, "power": power,
                               "seed": seed, "kind": "away"})
            self.scorches.append({"xy": end, "t0": now, "r": w * 0.012 * (0.6 + 0.6 * power)})
            self._burst(end, w * 0.45, power)
            self.shake_until, self.shake_power = now + 0.1, 0.3 * power
            return
        end = self._impact(small, xy * s, d) / s
        self.bolts.append({"start": xy.copy(), "end": end, "t0": now, "power": power,
                           "seed": seed, "kind": "side"})
        self.scorches.append({"xy": end, "t0": now, "r": w * 0.035 * (0.6 + 0.6 * power)})
        self._burst(end, w, power)
        self.shake_until = now + 0.12 + 0.12 * power
        self.shake_power = power

    def _impact(self, small, start, d) -> np.ndarray:
        """First object edge along the throw direction (small-image coords)."""
        sh, sw = small.shape[:2]
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0), 60, 140)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        p = start + d * 3.0                                   # just past the fingertips
        region = self.hand_region if self.hand_region is not None and self.hand_region.shape == edges.shape else None
        step = 1.0
        last = p
        while 0 <= p[0] < sw - 1 and 0 <= p[1] < sh - 1:
            ix, iy = int(p[0]), int(p[1])
            if edges[iy, ix] and (region is None or not region[iy, ix]):   # not your own hand
                return p
            last = p
            p = p + d * step
        return np.float32([np.clip(last[0], 0, sw - 1), np.clip(last[1], 0, sh - 1)])

    def _crack_lines(self, xy, w, power):
        return crack_lines(self.rng, xy, w, power)

    def _burst(self, xy, w, power: float = 1.0) -> None:
        n = int(40 + 90 * power)
        ang = self.rng.random(n) * 2 * math.pi
        spd = w * (0.15 + self.rng.random(n) * 0.55)
        new = np.zeros((n, 7), np.float32)
        new[:, 0], new[:, 1] = xy[0], xy[1]
        new[:, 2], new[:, 3] = np.cos(ang) * spd, np.sin(ang) * spd - w * 0.15
        new[:, 4] = 0.6 + self.rng.random(n) * 0.6
        new[:, 5] = w * (0.002 + self.rng.random(n) * 0.004)
        new[:, 6] = self.rng.random(n)
        self.sparks = np.concatenate([self.sparks, new])[-600:]

    # ---------------------------------------------------------------- drawing

    def _bolt_path(self, a, b, rng, rough):
        pts = [a, b]
        disp = float(np.linalg.norm(b - a)) * rough
        for _ in range(6):
            out = [pts[0]]
            for p, q in zip(pts[:-1], pts[1:]):
                mid = (p + q) / 2
                n = np.float32([-(q - p)[1], (q - p)[0]])
                n /= max(1e-6, float(np.linalg.norm(n)))
                out += [mid + n * rng.normal(0, disp), q]
            pts = out
            disp *= 0.55
        return np.float32(pts)

    def _draw(self, img: np.ndarray, now: float) -> np.ndarray:
        active = [b for b in self.bolts if now - b["t0"] < self.BOLT_TIME]
        self.bolts = active
        self.scorches = [c for c in self.scorches if now - c["t0"] < 3.5]
        self.cracks = [c for c in self.cracks if now - c["t0"] < 3.0]
        if not active and not self.scorches and len(self.sparks) == 0 and self.charge is None and not self.cracks:
            return img
        h, w = img.shape[:2]
        out = img.copy()

        # scorch marks on whatever was hit (dark burn + glowing embers)
        for c in self.scorches:
            age = now - c["t0"]
            fade = max(0.0, 1.0 - age / 3.5)
            r = int(c["r"] * (1 + min(age, 0.3)))
            x, y = int(c["xy"][0]), int(c["xy"][1])
            x0, y0, x1, y1 = max(0, x - 2 * r), max(0, y - 2 * r), min(w, x + 2 * r), min(h, y + 2 * r)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
            burn = np.clip(1.0 - d / 1.4, 0, 1) ** 1.5 * 0.75 * fade
            ember = np.clip(1.0 - np.abs(d - 0.9) / 0.35, 0, 1) * fade * (0.6 + 0.4 * math.sin(now * 20 + x))
            roi = out[y0:y1, x0:x1].astype(np.float32)
            roi *= (1.0 - burn)[:, :, None]
            roi += ember[:, :, None] * np.float32([20, 110, 255])
            out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

        s = 0.5
        canvas = np.zeros((int(h * s), int(w * s), 3), np.uint8)
        flash = 0.0
        for b in active:
            age = now - b["t0"]
            flash = max(flash, 1.0 - age / 0.12)
            # new random shape each frame = flicker; same seed family per bolt
            rng = np.random.default_rng(b["seed"] + int(age * 40))
            fade = 1.0 - age / self.BOLT_TIME
            col = (255, int(170 + 60 * fade), int(110 + 90 * fade))      # electric blue
            pw = b.get("power", 1.0)
            kind = b.get("kind", "side")
            if kind == "camera":
                # bolts bursting out of the fingertip towards the viewer
                for k in range(int(5 + 5 * pw)):
                    ang = rng.random() * 2 * math.pi
                    far = b["start"] + np.float32([math.cos(ang), math.sin(ang)]) * w * rng.uniform(0.25, 0.7)
                    path = (self._bolt_path(b["start"], far, rng, 0.22) * s).astype(np.int32)
                    cv2.polylines(canvas, [path], False, col, max(2, int(w * 0.006 * s * (0.6 + pw))), cv2.LINE_AA)
                    cv2.polylines(canvas, [path], False, (255, 255, 255), 1, cv2.LINE_AA)
                c = (b["start"] * s).astype(int)
                cv2.circle(canvas, (int(c[0]), int(c[1])), int(w * 0.05 * s * fade * (0.6 + pw)), (255, 240, 220), -1, cv2.LINE_AA)
                flash = max(flash, 1.6 * (1.0 - age / 0.2))
                continue
            main = self._bolt_path(b["start"], b["end"], rng, 0.2)
            line = (main * s).astype(np.int32)
            thick = max(2, int(w * 0.0035 * s * (0.6 + pw)))
            if kind == "away":
                # perspective: thick at your hand, thin far away
                n = len(line) - 1
                for i in range(n):
                    t = max(1, int(round(thick * (1.0 - 0.85 * i / n))))
                    cv2.line(canvas, tuple(line[i]), tuple(line[i + 1]), col, t, cv2.LINE_AA)
                cv2.polylines(canvas, [line], False, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [line], False, col, thick, cv2.LINE_AA)
                cv2.polylines(canvas, [line], False, (255, 255, 255), 1, cv2.LINE_AA)    # white-hot core
            for _ in range(3 if kind == "side" else 1):    # side branches
                i = int(rng.integers(len(main) // 5, len(main) - 2))
                p = main[i]
                d = main[-1] - main[0]
                d = d / max(1e-6, float(np.linalg.norm(d)))
                ang = math.atan2(d[1], d[0]) + rng.choice([-1, 1]) * rng.uniform(0.4, 0.9)
                q = p + np.float32([math.cos(ang), math.sin(ang)]) * float(np.linalg.norm(main[-1] - main[0])) * rng.uniform(0.12, 0.3)
                br = self._bolt_path(p, q, rng, 0.18)
                cv2.polylines(canvas, [(br * s).astype(np.int32)], False, col, 1, cv2.LINE_AA)
            # electricity in the hand
            hx, hy = (b["start"] * s).astype(int)
            cv2.circle(canvas, (int(hx), int(hy)), int(w * 0.012 * s), (255, 210, 160), -1, cv2.LINE_AA)

        # charging: lightning gathers around the fingertip, bigger as it charges
        if self.charge is not None:
            tip, d, level = self.charge
            c = tip * s
            core = w * (0.006 + 0.012 * level) * s
            cv2.circle(canvas, (int(c[0]), int(c[1])), max(2, int(core)), (255, 235, 210), -1, cv2.LINE_AA)
            for _ in range(int(3 + 7 * level)):
                ang = self.rng.random() * 2 * math.pi
                reach = w * (0.025 + 0.05 * level) * (0.5 + self.rng.random())
                end = tip + np.float32([math.cos(ang), math.sin(ang)]) * reach
                arc = self._bolt_path(tip, end, self.rng, 0.35) * s
                cv2.polylines(canvas, [arc.astype(np.int32)], False, (255, 200, 130),
                              1 + int(level * 1.5), cv2.LINE_AA)

        # sparks
        if len(self.sparks):
            dt = 1 / 30
            p = self.sparks
            p[:, 0] += p[:, 2] * dt
            p[:, 1] += p[:, 3] * dt
            p[:, 3] += w * 0.9 * dt                                    # gravity
            p[:, 4] -= dt
            self.sparks = p[p[:, 4] > 0]
            for x, y, vx, vy, life, size, hue in self.sparks:
                col = (int(180 * hue), int(200 + 55 * life), 255) if hue > 0.4 else (255, 230, 200)
                a = (int(x * s), int(y * s))
                b2 = (int((x - vx * 0.02) * s), int((y - vy * 0.02) * s))
                cv2.line(canvas, a, b2, col, max(1, int(size * s)), cv2.LINE_AA)

        glow = cv2.GaussianBlur(canvas, (0, 0), w * 0.005)
        layer = cv2.resize(cv2.add(canvas, cv2.add(glow, glow)), (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.add(out, layer)
        for c in self.cracks:                                      # cracked screen (hit the camera)
            age = now - c["t0"]
            a = min(1.0, 3.0 - age) if age > 2.0 else 1.0
            over = out.copy()
            for ln in c["lines"]:
                pts = np.round(ln * 4).astype(np.int32)                                    # sub-pixel
                cv2.polylines(over, [pts], False, (60, 60, 60), 2, cv2.LINE_AA, 2)          # shadow side
                cv2.polylines(over, [pts + 4], False, (250, 250, 255), 1, cv2.LINE_AA, 2)   # glinting edge
            # the glass is a little whiter around the shattered centre
            x, y = int(c["xy"][0]), int(c["xy"][1])
            cv2.circle(over, (x, y), int(w * 0.02), (235, 235, 240), -1, cv2.LINE_AA)
            out = cv2.addWeighted(over, 0.85 * a, out, 1.0 - 0.85 * a, 0)
        if flash > 0:                                              # blue-white flash
            out = cv2.addWeighted(out, 1.0, np.full_like(out, (255, 200, 160)), 0.35 * min(flash, 1.6), 0)
        if now < self.shake_until and self.shake_power > 0:        # impact shake
            amp = max(1, int(w * 0.012 * self.shake_power))
            dx, dy = self.rng.integers(-amp, amp + 1, 2)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return out
