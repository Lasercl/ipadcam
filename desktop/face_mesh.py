"""3D face mesh tracking and mesh-warped masks (like AR effects in video-call apps).

* FaceMeshTracker: MediaPipe Face Landmarker model (Apache-2.0), run with
  LiteRT. Gives 478 3D landmarks (incl. irises) every frame in ~4 ms. The
  face is found once with the YuNet detector, then followed from frame to
  frame using the previous landmarks (like MediaPipe does).
* MeshRenderer: wraps a flat mask template onto the face mesh (898 official
  triangles + rings around the face), so masks bend with head turns and
  open with the mouth.

data/canonical_face.npz holds MediaPipe's canonical face model (468 vertices,
898 triangles) from mediapipe/modules/face_geometry/data (Apache-2.0).
"""

from __future__ import annotations

import math
import os
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CANONICAL = os.path.join(HERE, "data", "canonical_face.npz")

# Face outline, in order around the face (MediaPipe FACEMESH_FACE_OVAL).
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
R_EYE_CORNERS, L_EYE_CORNERS = (33, 133), (362, 263)
R_IRIS, L_IRIS = 468, 473
UPPER_LIP, LOWER_LIP = 13, 14
FOREHEAD, CHIN = 10, 152


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------

class FaceMeshTracker:
    SIZE = 256

    def __init__(self, task_path: str, detector) -> None:
        from ai_edge_litert.interpreter import Interpreter  # optional dependency

        with zipfile.ZipFile(task_path) as z:
            model = z.read("face_landmarks_detector.tflite")
        self.it = Interpreter(model_content=model, num_threads=2)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out_lm = self.out_flag = None
        for d in self.it.get_output_details():
            n = int(np.prod(d["shape"]))
            if n == 1434:
                self.out_lm = d["index"]
            elif tuple(d["shape"]) == (1, 1, 1, 1):   # face presence (logit)
                self.out_flag = d["index"]
        self.detector = detector          # ai_effects.FaceFinder (YuNet)
        self.prev: np.ndarray | None = None

    # roi = (centre x, centre y, size, angle)
    def _roi_from_landmarks(self, lm: np.ndarray):
        xy = lm[:468, :2]
        x0, y0 = xy.min(axis=0)
        x1, y1 = xy.max(axis=0)
        r, l = lm[R_EYE_CORNERS[0], :2], lm[L_EYE_CORNERS[1], :2]
        angle = math.atan2(l[1] - r[1], l[0] - r[0])
        return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.5, angle

    def _roi_from_detection(self, f: np.ndarray):
        x, y, w, h = f[:4]
        angle = math.atan2(f[7] - f[5], f[6] - f[4])
        return x + w / 2, y + h / 2, max(w, h) * 1.6, angle

    def _run(self, img: np.ndarray, roi):
        cx, cy, size, ang = roi
        s = self.SIZE / max(1.0, size)
        ca, sa = math.cos(-ang), math.sin(-ang)
        m = np.float32([[s * ca, -s * sa, self.SIZE / 2 - s * (ca * cx - sa * cy)],
                        [s * sa, s * ca, self.SIZE / 2 - s * (sa * cx + ca * cy)]])
        crop = cv2.warpAffine(img, m, (self.SIZE, self.SIZE), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.it.set_tensor(self.inp, x[None])
        self.it.invoke()
        lm = self.it.get_tensor(self.out_lm).reshape(478, 3).copy()
        flag = 1.0
        if self.out_flag is not None:
            flag = 1.0 / (1.0 + math.exp(-float(self.it.get_tensor(self.out_flag).ravel()[0])))
        inv = cv2.invertAffineTransform(m)
        xy = cv2.transform(lm[None, :, :2], inv)[0]
        lm[:, :2] = xy
        lm[:, 2] *= size / self.SIZE
        return lm, flag

    def track(self, img: np.ndarray) -> np.ndarray | None:
        """478 x 3 landmarks of the biggest face, or None."""
        lm = None
        if self.prev is not None:
            lm, flag = self._run(img, self._roi_from_landmarks(self.prev))
            if flag < 0.5:
                lm = None
        if lm is None:
            faces = self.detector.find(img)
            if len(faces) == 0:
                self.prev = None
                return None
            f = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
            lm, flag = self._run(img, self._roi_from_detection(f))
            if flag < 0.5:
                self.prev = None
                return None
        lm = self._smooth(lm)
        self.prev = lm
        return lm

    def _smooth(self, lm: np.ndarray) -> np.ndarray:
        """Steady when still (hides jitter), immediate when you really move."""
        if self.prev is None:
            return lm
        face = max(1.0, float(np.linalg.norm(lm[FOREHEAD, :2] - lm[CHIN, :2])))
        move = float(np.abs(lm[:468, :2] - self.prev[:468, :2]).mean()) / face
        w = 0.55 if move < 0.004 else 0.3 if move < 0.012 else 0.0
        return self.prev * w + lm * (1.0 - w) if w else lm


def mouth_open(lm: np.ndarray) -> float:
    """0 = closed, ~0.1+ = wide open (relative to face height)."""
    face = max(1.0, float(np.linalg.norm(lm[FOREHEAD, :2] - lm[CHIN, :2])))
    return float(np.linalg.norm(lm[UPPER_LIP, :2] - lm[LOWER_LIP, :2])) / face


def anchor_points(lm: np.ndarray, iris: bool = False) -> np.ndarray:
    """[right eye, left eye, mouth centre] like the 2D effects use."""
    if iris:
        r, l = lm[R_IRIS, :2], lm[L_IRIS, :2]
    else:
        r = lm[list(R_EYE_CORNERS), :2].mean(axis=0)
        l = lm[list(L_EYE_CORNERS), :2].mean(axis=0)
    mouth = lm[[UPPER_LIP, LOWER_LIP], :2].mean(axis=0)
    return np.float32([r, l, mouth])


# --------------------------------------------------------------------------
# Mesh-warped rendering
# --------------------------------------------------------------------------

_CANON: dict = {}


def _canonical():
    if not _CANON:
        d = np.load(CANONICAL)
        v = d["vertices"]
        _CANON["xy"] = np.stack([v[:, 0], -v[:, 1]], axis=1).astype(np.float32)   # y down
        _CANON["tris"] = d["triangles"].astype(np.int32)
    return _CANON["xy"], _CANON["tris"]


class MeshRenderer:
    """Wraps a template (BGR + alpha, optional additive glow) onto the face.

    `tpl_pts` are the template's [right eye, left eye, mouth] anchor points:
    the canonical face is placed on the template with them, once.
    `rings` extend the mesh beyond the face outline (for helmets / hoods).
    """

    def __init__(self, tpl: np.ndarray, alpha: np.ndarray, tpl_pts: np.ndarray,
                 rings=(1.3, 1.75, 2.4), glow: np.ndarray | None = None) -> None:
        self.tpl, self.alpha, self.glow = tpl, alpha.astype(np.float32), glow
        self.rings = rings
        cxy, tris = _canonical()
        anchors = np.float32([cxy[list(R_EYE_CORNERS)].mean(axis=0), cxy[list(L_EYE_CORNERS)].mean(axis=0),
                              cxy[[UPPER_LIP, LOWER_LIP]].mean(axis=0)])
        m, _ = cv2.estimateAffinePartial2D(anchors, np.float32(tpl_pts))
        src = cv2.transform(cxy[None], m)[0]
        src_all, ring_tris = self._add_rings(src)
        self.src = src_all.astype(np.float32)
        all_tris = np.concatenate([tris, ring_tris]).astype(np.int32)
        # skip triangles that are fully transparent in the template (faster)
        keep = []
        h, w = self.alpha.shape
        scratch = np.zeros((h, w), np.uint8)
        vis = (self.alpha > 0.01).astype(np.uint8)
        if glow is not None:
            vis |= (glow.max(axis=2) > 0).astype(np.uint8)
        for t in all_tris:
            pts = np.round(self.src[t]).astype(np.int32)
            x0, y0 = np.clip(pts.min(axis=0), 0, [w - 1, h - 1])
            x1, y1 = np.clip(pts.max(axis=0) + 1, 1, [w, h])
            if x1 <= x0 or y1 <= y0:
                keep.append(False)
                continue
            scratch[y0:y1, x0:x1] = 0
            cv2.fillConvexPoly(scratch, pts, 1)
            keep.append(bool((scratch[y0:y1, x0:x1] & vis[y0:y1, x0:x1]).any()))
        self.tris = all_tris[np.array(keep, bool)]
        self.n_ring_pts = len(self.src) - 468

    def _add_rings(self, pts: np.ndarray):
        oval = pts[OVAL]
        centre = oval.mean(axis=0)
        all_pts = [pts]
        tris = []
        inner = np.array(OVAL)
        n = len(OVAL)
        base = len(pts)
        for k, r in enumerate(self.rings):
            ring = centre + (oval - centre) * r
            all_pts.append(ring)
            outer = np.arange(base + k * n, base + (k + 1) * n)
            for i in range(n):
                a, b = inner[i], inner[(i + 1) % n]
                c, d = outer[i], outer[(i + 1) % n]
                tris += [(a, b, c), (b, d, c)]
            inner = outer
        return np.concatenate(all_pts), np.array(tris, np.int32)

    def render(self, img: np.ndarray, lm: np.ndarray, tpl: np.ndarray | None = None) -> None:
        """Draw onto `img` in place. `tpl` replaces the BGR template for this
        frame (for animated templates)."""
        tpl = self.tpl if tpl is None else tpl
        H, W = img.shape[:2]
        face = lm[:468, :2].astype(np.float32)
        z = lm[:468, 2].astype(np.float32)
        oval = face[OVAL]
        centre = oval.mean(axis=0)
        pts = [face] + [centre + (oval - centre) * r for r in self.rings]
        dst = np.concatenate(pts)
        zfar = float(z.max()) + 1.0
        depth = np.concatenate([z] + [np.full(len(OVAL), zfar + k) for k in range(len(self.rings))])

        tri_dst = dst[self.tris]                                         # (M,3,2)
        x0, y0 = np.floor(tri_dst.reshape(-1, 2).min(axis=0)).astype(int)
        x1, y1 = np.ceil(tri_dst.reshape(-1, 2).max(axis=0)).astype(int) + 1
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        rw, rh = x1 - x0, y1 - y0
        # big overlays (hoods, helmets): work at half size, then scale up
        k = 0.5 if rw * rh > 90_000 else 1.0
        full_w, full_h = rw, rh
        rw, rh = max(2, int(rw * k)), max(2, int(rh * k))
        tri_roi = (tri_dst - np.float32([x0, y0])) * k

        # per-triangle affine: ROI pixel -> template pixel
        D = np.concatenate([tri_roi, np.ones((len(self.tris), 3, 1), np.float32)], axis=2)
        S = self.src[self.tris]
        det = np.linalg.det(D)
        ok = np.abs(det) > 1e-2
        D[~ok] = np.eye(3, dtype=np.float32)
        A = np.linalg.solve(D, S)                                        # (M,3,2)

        # rasterise triangle ids, far ones first so near ones win
        ids = np.full((rh, rw), -1, np.int32)
        order = np.argsort(-depth[self.tris].mean(axis=1))
        fixed = np.round(tri_roi * 4).astype(np.int32)                   # 2 bits sub-pixel
        for t in order:
            if ok[t]:
                cv2.fillConvexPoly(ids, fixed[t], int(t), cv2.LINE_8, 2)
        ys, xs = np.nonzero(ids >= 0)
        if len(xs) == 0:
            return
        a = A[ids[ys, xs]]
        xf, yf = xs.astype(np.float32), ys.astype(np.float32)
        mapx = np.full((rh, rw), -1.0, np.float32)
        mapy = np.full((rh, rw), -1.0, np.float32)
        mapx[ys, xs] = a[:, 0, 0] * xf + a[:, 1, 0] * yf + a[:, 2, 0]
        mapy[ys, xs] = a[:, 0, 1] * xf + a[:, 1, 1] * yf + a[:, 2, 1]

        fg = cv2.remap(tpl, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        al = cv2.remap(self.alpha, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        gl = None
        if self.glow is not None:
            gl = cv2.remap(self.glow, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if k != 1.0:
            size = (full_w, full_h)
            fg = cv2.resize(fg, size, interpolation=cv2.INTER_LINEAR)
            al = cv2.resize(al, size, interpolation=cv2.INTER_LINEAR)
            if gl is not None:
                gl = cv2.resize(gl, size, interpolation=cv2.INTER_LINEAR)
        roi = img[y0:y1, x0:x1]
        out = cv2.blendLinear(fg, roi, al, 1.0 - al)
        if gl is not None:
            out = cv2.add(out, gl)
        img[y0:y1, x0:x1] = out
