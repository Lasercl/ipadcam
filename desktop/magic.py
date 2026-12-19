"""Green magic orb power.

  * open palm (all five fingers straight): a glowing green orb forms in your
    palm and grows while you hold it
  * tuck your thumb into your palm: the orb is thrown the way your PALM faces - sideways/up/down it flies across, leaving a trail, and
    explodes on the first object (shockwave, sparks, a glowing green stain);
    palm to the camera: it hits the screen (cracked glass glowing green);
    palm away: it flies off into the distance and pops

Uses the same 3D hand tracker as the Zeus power (MediaPipe Hand Landmarker),
read from the clean camera picture, so it works on top of any other effect.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

GREEN = (30, 200, 45)         # BGR (glow is added on top, so keep the base darker)
CORE = (120, 255, 140)


def _extended(w: np.ndarray, m: int, p: int, d: int, t: int) -> bool:
    a, b, c = w[p] - w[m], w[d] - w[p], w[t] - w[d]
    cos1 = float(np.dot(a, b)) / max(1e-9, float(np.linalg.norm(a) * np.linalg.norm(b)))
    cos2 = float(np.dot(b, c)) / max(1e-9, float(np.linalg.norm(b) * np.linalg.norm(c)))
    length = float(np.linalg.norm(a) + np.linalg.norm(b) + np.linalg.norm(c))
    reach = float(np.linalg.norm(w[t] - w[m])) / max(1e-9, length)
    return (cos1 > 0.7 and cos2 > 0.7) or reach > 0.88


def _folded(w: np.ndarray, p: int, t: int) -> bool:
    return np.linalg.norm(w[t] - w[0]) < np.linalg.norm(w[p] - w[0]) * 1.05


def hand_pose(lm: np.ndarray, world: np.ndarray | None) -> str:
    """'open' (five fingers straight), 'four' (four straight, thumb folded in),
    'fist' (all folded) or 'other'."""
    if world is None:
        return "other"
    fingers = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    straight = [_extended(world, *f) for f in fingers]
    folded = [_folded(world, f[1], f[3]) for f in fingers]
    palm = max(1e-6, float(np.linalg.norm(world[0] - world[5])))
    # thumb folded = its tip is close to ANY part of the palm (index base, palm
    # centre, ring/pinky base ... wherever you tuck it)
    palm_pts = [world[k] for k in (5, 6, 9, 10, 13, 14, 17)] + [world[[0, 5, 9, 13, 17]].mean(axis=0)]
    thumb = min(float(np.linalg.norm(world[4] - p)) for p in palm_pts) / palm
    if all(straight) and thumb > 0.4:
        return "open"
    if all(straight) and thumb < 0.33:
        return "four"
    if all(folded):
        return "fist"
    return "other"


def thumb_tuck(world: np.ndarray) -> float:
    """How far the thumb tip is from the palm (palm-sizes): ~0.6 sticking
    out, below ~0.33 tucked into the palm (wherever on the palm)."""
    palm = max(1e-6, float(np.linalg.norm(world[0] - world[5])))
    pts = [world[k] for k in (5, 6, 9, 10, 13, 14, 17)] + [world[[0, 5, 9, 13, 17]].mean(axis=0)]
    return min(float(np.linalg.norm(world[4] - p)) for p in pts) / palm


def finger_direction(lm: np.ndarray, world: np.ndarray | None):
    """Where the four fingers point: (2D direction on screen, at_camera?)."""
    d2 = lm[12, :2] - lm[0, :2]
    n2 = float(np.linalg.norm(d2))
    d2 = (d2 / max(1e-6, n2)).astype(np.float32)
    if world is None:
        return d2, False
    d3 = world[12] - world[0]
    d3 = d3 / max(1e-9, float(np.linalg.norm(d3)))
    if np.hypot(d3[0], d3[1]) > 0.2:
        d2 = (np.float32([d3[0], d3[1]]) / float(np.hypot(d3[0], d3[1]))).astype(np.float32)
    # foreshortening: the hand looks short on screen when the fingers point at the lens
    short = (n2 / max(1e-6, float(np.linalg.norm(lm[0, :2] - lm[5, :2])))) /         max(1e-6, float(np.linalg.norm(world[12] - world[0]) / max(1e-9, float(np.linalg.norm(world[0] - world[5])))))
    return d2, bool(d3[2] < -0.85 and short < 0.6)


class MagicOrb:
    W = 320                     # analysis width for finding what the orb hits
    FULL_CHARGE = 1.5           # seconds to grow to full size
    THROW_SPEED = 1.1           # frame-widths per second that counts as a throw
    FLY_SPEED = 1.6             # how fast the orb flies (frame-widths per second)

    def __init__(self, log=print) -> None:
        self.log = log
        self.hand = None                    # shared hand tracker (set by the effect engine)
        self.palm = None
        self.rng = np.random.default_rng()
        self.thumb_in = False               # thumb tucked into the palm?
        self.last_seen = 0.0
        self.open_score = 0                 # debounce for the open palm
        self.fist_score = 0
        self.four_score = 0
        self.charge_since = None
        self.palm = None                    # (centre xy, size px) of the open palm
        self.track: list = []               # recent (time, palm centre) for throw speed
        self.orbs: list[dict] = []          # flying orbs
        self.blasts: list[dict] = []        # explosions on objects
        self.splats: list[dict] = []        # slime on the screen
        self.parts = np.zeros((0, 7), np.float32)   # x y vx vy life size kind
        self.edges = None
        self.last_t = time.monotonic()
        self.prev_gray = None       # for detecting the throw (fast motion)
        self.motion = None          # pixels that moved this frame (your own hand)
        self.hand_mask = None       # the tracked hand's outline (also not a target)
        self.normal = None          # which way the palm faces (3D)
        self.prev_c = None
        self.prev_d = None
        self.fast_frames = 0

    # ------------------------------------------------------------------ input

    def update(self, img: np.ndarray, source: np.ndarray | None = None, hand_lm=None) -> np.ndarray:
        now = time.monotonic()
        dt = max(1 / 120, min(0.1, now - self.last_t))
        self.last_t = now
        src = img if source is None or source.shape != img.shape else source
        h, w = img.shape[:2]
        s = self.W / w
        small = cv2.resize(src, (self.W, max(16, int(h * s))), interpolation=cv2.INTER_AREA)
        self.edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0), 60, 140),
                                np.ones((2, 2), np.uint8))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        self._throw(gray, s, dt, w)          # (only keeps the motion mask: your own hand isn't a target)
        self.prev_gray = gray
        self._gesture(hand_lm, w, h, s, now)
        self._fly(dt, w, h, s, now)
        return self._draw(img, dt, now)

    def _throw(self, gray, s, dt, w):
        """A fast compact moving patch starting at the charged orb = a throw.
        (A thrown hand is a blur the hand tracker can't follow, so this uses
        frame differencing.) Returns the direction, or None."""
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.motion = None
            return None
        if self.charge_since is None:
            self.motion = cv2.dilate((cv2.absdiff(gray, self.prev_gray) > 16).astype(np.uint8), np.ones((9, 9), np.uint8))
            self.prev_c, self.prev_d, self.fast_frames = None, None, 0
            return None
        moving = (cv2.absdiff(gray, self.prev_gray) > 16).astype(np.uint8)
        moving = cv2.dilate(cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
        self.motion = cv2.dilate(moving, np.ones((9, 9), np.uint8))     # your moving hand (not a target)
        total = int(moving.sum())
        if total < moving.size * 0.002:
            self.prev_c, self.prev_d, self.fast_frames = None, None, 0
            return None
        n, labels, stats, cents = cv2.connectedComponentsWithStats(moving, connectivity=8)
        order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
        region = labels == order[0]
        area = int(stats[order[0], cv2.CC_STAT_AREA])
        if len(order) > 1 and stats[order[1], cv2.CC_STAT_AREA] > area * 0.4:
            region |= labels == order[1]                       # where the hand was + where it is
            area += int(stats[order[1], cv2.CC_STAT_AREA])
        if area < total * 0.6 or area > moving.size * 0.2:
            self.prev_c, self.prev_d, self.fast_frames = None, None, 0
            return None
        ys, xs = np.nonzero(region)
        c = np.float32([xs.mean(), ys.mean()])
        result = None
        if self.prev_c is not None:
            v = (c - self.prev_c) / (self.W * dt)
            speed = float(np.linalg.norm(v))
            d = v / max(1e-6, speed)
            if speed > self.THROW_SPEED:
                same = self.prev_d is not None and float(np.dot(d, self.prev_d)) > 0.7
                self.fast_frames = self.fast_frames + 1 if same else 1
                self.prev_d = d
                # must start at the orb (not some other movement in the picture)
                near = self.palm is not None and float(np.linalg.norm(self.prev_c / s - self.palm[0])) < self.palm[1] * 4
                if self.fast_frames >= 2 and near:
                    lead = int(np.argmax(xs * d[0] + ys * d[1]))        # front of the moving hand
                    result = (d.astype(np.float32), np.float32([xs[lead], ys[lead]]) / s)
            else:
                self.fast_frames, self.prev_d = 0, None
        self.prev_c = c
        return result

    def _gesture(self, lm, w, h, s, now, throw=None) -> None:
        """The whole rule: open hand = the orb charges; tuck your thumb into
        your palm = the orb is thrown the way your palm faces."""
        world = self.hand.world if (self.hand is not None and lm is not None) else None
        self.hand_mask = None
        self.normal = None
        if lm is None or world is None:
            # hand not seen: keep the orb a moment (tracking hiccup), then drop it
            if self.charge_since is not None and now - self.last_seen > 0.7:
                self.charge_since = None
            return
        self.last_seen = now
        hull = cv2.convexHull((lm[:, :2] * s).astype(np.int32))
        m = np.zeros(self.edges.shape, np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        self.hand_mask = cv2.dilate(m, np.ones((9, 9), np.uint8))     # your hand is never a target
        # the orb floats in front of the palm, sized from the palm
        import hand_tracker
        centre = lm[[0, 5, 9, 13, 17], :2].mean(axis=0)
        size = max(1.0, float(np.linalg.norm(lm[9, :2] - lm[0, :2])))
        self.normal = hand_tracker.palm_normal(world, self.hand.handedness)
        self.palm = ((centre + self.normal[:2] * size * 0.55).astype(np.float32), size)

        thumb = thumb_tuck(world)
        # thumb with hysteresis: out above 0.4, tucked in below 0.33
        if self.thumb_in and thumb > 0.4:
            self.thumb_in = False
        elif not self.thumb_in and thumb < 0.33:
            self.thumb_in = True
            if self.charge_since is not None:      # thumb just tucked in: THROW
                level = min(1.0, (now - self.charge_since) / self.FULL_CHARGE)
                if level > 0.05:
                    self._throw_orb(level, w, h, now)
                    return
        pose = hand_pose(lm, world)
        self.open_score = min(6, self.open_score + 1) if pose == "open" else max(0, self.open_score - 1)
        if self.open_score >= 2 and self.charge_since is None:
            self.charge_since = now                   # open hand: start charging

    def _throw_orb(self, level, w, h, now) -> None:
        n = self.normal
        self.open_score = 0
        if n[2] < -0.7:
            self._to_camera(self.palm[0], level, w, h, now)              # palm at the camera
        elif n[2] > 0.7:
            self._launch(self.palm[0], np.float32(n[:2]), level, w, now, away=True)   # palm away: into the room
        else:
            d = n[:2] / max(1e-6, float(np.linalg.norm(n[:2])))
            self._launch(self.palm[0], d.astype(np.float32), level, w, now)          # sideways / up / down

    # -------------------------------------------------------------- actions

    def _orb_radius(self, level: float) -> float:
        palm = self.palm[1] if self.palm is not None else 100.0
        return palm * (0.18 + 0.27 * level)           # full charge ~ the size of your palm

    def _launch(self, pos, d, level, w, now, away: bool = False) -> None:
        self.charge_since = None
        self.open_score = 0
        speed = self.FLY_SPEED * w * (0.25 if away else 1.0)
        self.orbs.append({"pos": pos.copy(), "start": pos.copy(), "vel": d * speed, "away": away,
                          "r": self._orb_radius(level), "t0": now, "level": level, "trail": []})

    def _to_camera(self, pos, level, w, h, now) -> None:
        self.charge_since = None
        self.open_score = 0
        self.fist_score = 0
        import zeus
        self.splats.append({"xy": pos.copy(), "t0": now, "level": level,
                            "lines": zeus.crack_lines(self.rng, pos, w, 0.5 + 0.5 * level)})
        self._burst(pos, w * 0.8, level, n=60)

    def _fly(self, dt, w, h, s, now) -> None:
        keep = []
        for o in self.orbs:
            prev = o["pos"].copy()
            o["pos"] = o["pos"] + o["vel"] * dt
            o["trail"] = (o["trail"] + [prev])[-14:]
            if o.get("away"):
                age = now - o["t0"]
                o["r"] = o["r"] * math.exp(-2.8 * dt)       # gets smaller as it flies away
                if age > 0.7:
                    self.blasts.append({"xy": o["pos"].copy(), "t0": now, "level": o["level"] * 0.4, "r": o["r"]})
                    self._burst(o["pos"], w * 0.3, o["level"] * 0.5, n=25)
                else:
                    keep.append(o)
                continue
            hit = None
            # look for an object edge along the way (every pixel), ignoring your
            # own hand and the first stretch after leaving it
            steps = int(np.linalg.norm(o["pos"] - prev) * s) + 2
            for k in np.linspace(0, 1, steps):
                q = prev + (o["pos"] - prev) * k
                if np.linalg.norm(q - o["start"]) < w * 0.06:
                    continue
                p = q * s
                ix, iy = int(p[0]), int(p[1])
                if not (0 <= ix < self.edges.shape[1] and 0 <= iy < self.edges.shape[0]):
                    continue
                mine = (self.motion is not None and self.motion.shape == self.edges.shape and self.motion[iy, ix]) or                        (self.hand_mask is not None and self.hand_mask[iy, ix])
                if self.edges[iy, ix] and not mine:
                    hit = q
                    break
            x, y = o["pos"]
            if hit is None and (x < 0 or y < 0 or x >= w or y >= h):
                hit = np.float32([np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)])
            if hit is None and now - o["t0"] > 2.5:
                continue
            if hit is not None:
                self.blasts.append({"xy": hit, "t0": now, "level": o["level"], "r": o["r"]})
                self._burst(hit, w, o["level"])
            else:
                keep.append(o)
        self.orbs = keep

    def _burst(self, xy, w, level, n=None) -> None:
        n = n or int(50 + 80 * level)
        ang = self.rng.random(n) * 2 * math.pi
        spd = w * (0.1 + self.rng.random(n) * 0.5) * (0.6 + level)
        new = np.zeros((n, 7), np.float32)
        new[:, 0], new[:, 1] = xy[0], xy[1]
        new[:, 2], new[:, 3] = np.cos(ang) * spd, np.sin(ang) * spd
        new[:, 4] = 0.5 + self.rng.random(n) * 0.7
        new[:, 5] = w * (0.003 + self.rng.random(n) * 0.005)
        new[:, 6] = self.rng.random(n)
        self.parts = np.concatenate([self.parts, new])[-700:]

    # ---------------------------------------------------------------- drawing

    def _orb(self, canvas, c, r, now, s, level=1.0) -> None:
        cx, cy = int(c[0] * s), int(c[1] * s)
        rr = max(2, int(r * s))
        cv2.circle(canvas, (cx, cy), int(rr * 1.5), (10, 60, 22), -1, cv2.LINE_AA)   # outer glow body
        cv2.circle(canvas, (cx, cy), rr, GREEN, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(1, int(rr * 0.4)), CORE, -1, cv2.LINE_AA)
        spin = now * 5
        for k in range(3):                                                        # swirling arcs
            a0 = math.degrees(spin + k * 2.1)
            cv2.ellipse(canvas, (cx, cy), (int(rr * 1.25), int(rr * 0.8)), a0, 0, 220,
                        (60, 230, 90), max(1, rr // 8), cv2.LINE_AA)
        for k in range(int(4 + 6 * level)):                                       # orbiting sparkles
            a = spin * (0.7 + 0.1 * k) + k * 1.3
            d = rr * (1.4 + 0.3 * math.sin(now * 3 + k))
            cv2.circle(canvas, (int(cx + math.cos(a) * d), int(cy + math.sin(a) * d)),
                       max(1, rr // 10), (110, 255, 130), -1, cv2.LINE_AA)

    def _draw(self, img: np.ndarray, dt: float, now: float) -> np.ndarray:
        self.blasts = [b for b in self.blasts if now - b["t0"] < 2.5]
        self.splats = [sp for sp in self.splats if now - sp["t0"] < 3.5]
        level = min(1.0, (now - self.charge_since) / self.FULL_CHARGE) if self.charge_since else 0.0
        charging = self.charge_since is not None and self.palm is not None and now - self.last_seen < 0.3
        if not (charging or self.orbs or self.blasts or self.splats or len(self.parts)):
            return img
        h, w = img.shape[:2]
        out = img.copy()

        # green glow left on whatever was hit
        for b in self.blasts:
            age = now - b["t0"]
            fade = max(0.0, 1.0 - age / 2.5)
            r = int(b["r"] * 2.2)
            x, y = int(b["xy"][0]), int(b["xy"][1])
            x0, y0, x1, y1 = max(0, x - 2 * r), max(0, y - 2 * r), min(w, x + 2 * r), min(h, y + 2 * r)
            if x1 > x0 and y1 > y0:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / max(1, r)
                glow = np.clip(1.0 - d, 0, 1) ** 1.5 * 0.7 * fade
                roi = out[y0:y1, x0:x1].astype(np.float32)
                roi += glow[:, :, None] * np.float32([40, 160, 60])
                out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

        s = 0.5
        canvas = np.zeros((int(h * s), int(w * s), 3), np.uint8)
        if charging:
            self._orb(canvas, self.palm[0], self._orb_radius(level), now, s, level)
        for o in self.orbs:
            for i, p in enumerate(o["trail"]):                                   # fading trail
                k = (i + 1) / max(1, len(o["trail"]))
                cv2.circle(canvas, (int(p[0] * s), int(p[1] * s)), max(1, int(o["r"] * s * 0.7 * k)),
                           (int(30 * k), int(200 * k), int(60 * k)), -1, cv2.LINE_AA)
            self._orb(canvas, o["pos"], o["r"], now, s, o["level"])
        for b in self.blasts:                                                   # shockwave ring
            age = now - b["t0"]
            if age < 0.45:
                rr = int((b["r"] * (1.5 + 10 * age)) * s)
                th = max(1, int(b["r"] * s * 0.4 * (1 - age / 0.45)))
                cv2.circle(canvas, (int(b["xy"][0] * s), int(b["xy"][1] * s)), rr, (60, 230, 90), th, cv2.LINE_AA)
            if age < 0.15:
                cv2.circle(canvas, (int(b["xy"][0] * s), int(b["xy"][1] * s)), int(b["r"] * 1.6 * s), (40, 210, 60), -1, cv2.LINE_AA)
        if len(self.parts):                                                     # sparks
            p = self.parts
            p[:, 0] += p[:, 2] * dt
            p[:, 1] += p[:, 3] * dt
            p[:, 2] *= 0.96
            p[:, 3] = p[:, 3] * 0.96 + w * 0.25 * dt
            p[:, 4] -= dt
            self.parts = p[p[:, 4] > 0]
            for x, y, vx, vy, life, size, kind in self.parts:
                col = (40, 220, 70) if kind > 0.3 else (60, 230, 160)
                cv2.circle(canvas, (int(x * s), int(y * s)), max(1, int(size * s * (0.4 + life))), col, -1, cv2.LINE_AA)
        # the orb itself COVERS the picture (stays deep green even on a white wall);
        # only its glow is added on top
        glow = cv2.GaussianBlur(canvas, (0, 0), w * 0.008)
        sharp = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_LINEAR)
        a = sharp.max(axis=2).astype(np.float32) * (1.0 / 255.0)
        a = np.clip(a * 1.6, 0, 1)
        out = cv2.blendLinear(sharp, out, a, 1.0 - a)
        out = cv2.add(out, cv2.resize(cv2.multiply(glow, (0.7, 0.9, 0.7, 0)), (w, h), interpolation=cv2.INTER_LINEAR))

        # the orb hit the screen: cracked glass with green magic glowing in the cracks
        for sp in self.splats:
            age = now - sp["t0"]
            a = 1.0 if age < 2.5 else max(0.0, 3.5 - age)
            x, y = int(sp["xy"][0]), int(sp["xy"][1])
            if age < 0.25:                                            # green flash on impact
                flash = 1.0 - age / 0.25
                out = cv2.addWeighted(out, 1.0, np.full_like(out, (40, 200, 70)), 0.45 * flash, 0)
            glow_c = np.zeros((h // 2, w // 2, 3), np.uint8)
            over = out.copy()
            pulse = 0.75 + 0.25 * math.sin(now * 6)
            for ln in sp["lines"]:
                pts = np.round(ln * 4).astype(np.int32)
                cv2.polylines(over, [pts], False, (30, 45, 30), 2, cv2.LINE_AA, 2)             # dark edge
                cv2.polylines(over, [pts + 4], False, (170, 255, 190), 1, cv2.LINE_AA, 2)      # bright green crack
                cv2.polylines(glow_c, [np.round(ln * 0.5 * 4).astype(np.int32)], False,
                              (int(40 * pulse), int(230 * pulse), int(70 * pulse)), 2, cv2.LINE_AA, 2)
            cv2.circle(over, (x, y), int(w * 0.018), (150, 255, 170), -1, cv2.LINE_AA)        # shattered centre
            cv2.circle(glow_c, (x // 2, y // 2), int(w * 0.03), (40, 230, 70), -1, cv2.LINE_AA)
            out = cv2.addWeighted(over, 0.85 * a, out, 1.0 - 0.85 * a, 0)
            g = cv2.GaussianBlur(glow_c, (0, 0), w * 0.006)                                    # green glow in the cracks
            out = cv2.add(out, cv2.resize(cv2.multiply(g, (a * 1.4, a * 1.4, a * 1.4, 0)), (w, h)))
        return out
