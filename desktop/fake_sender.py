"""Fake iPad: serves the iPadCam protocol on localhost so the receiver can be
tested on Windows without an iPad.

    python fake_sender.py                      # moving test pattern
    python fake_sender.py --source webcam      # the laptop's own webcam

Then, in another terminal:
    python receiver.py --transport tcp --preview
"""

from __future__ import annotations

import argparse
import socket
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from protocol import DEFAULT_PORT, ControlLineReader, encode_frame


class Settings:
    def __init__(self, width: int, height: int, fps: int, quality: float, camera: str):
        self.lock = threading.Lock()
        self.width = width
        self.height = height
        self.fps = fps
        self.quality = quality
        self.camera = camera

    def apply(self, msg: dict) -> None:
        if msg.get("cmd") != "config":
            return
        with self.lock:
            if isinstance(msg.get("width"), int) and 16 <= msg["width"] <= 3840:
                self.width = msg["width"]
            if isinstance(msg.get("height"), int) and 16 <= msg["height"] <= 2160:
                self.height = msg["height"]
            if isinstance(msg.get("fps"), (int, float)) and 1 <= msg["fps"] <= 60:
                self.fps = int(msg["fps"])
            if isinstance(msg.get("quality"), (int, float)) and 0.05 <= msg["quality"] <= 1.0:
                self.quality = float(msg["quality"])
            if msg.get("camera") in ("front", "back"):
                self.camera = msg["camera"]

    def snapshot(self):
        with self.lock:
            return self.width, self.height, self.fps, self.quality, self.camera


class ClientSlot:
    """Holds the single connected client. A new client replaces the old one."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sock: socket.socket | None = None

    def replace(self, new: socket.socket) -> None:
        with self.lock:
            old, self.sock = self.sock, new
        if old is not None:
            print("[fake_sender] new client replaces the old one")
            _close(old)

    def drop(self, s: socket.socket) -> None:
        with self.lock:
            if self.sock is s:
                self.sock = None
        _close(s)

    def get(self) -> socket.socket | None:
        with self.lock:
            return self.sock


def _close(s: socket.socket) -> None:
    try:
        s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    s.close()


def control_reader(slot: ClientSlot, s: socket.socket, settings: Settings) -> None:
    reader = ControlLineReader()
    try:
        while True:
            data = s.recv(4096)
            if not data:
                break
            for msg in reader.feed(data):
                print(f"[fake_sender] control: {msg}")
                settings.apply(msg)
    except OSError:
        pass


def accept_loop(server: socket.socket, slot: ClientSlot, settings: Settings) -> None:
    while True:
        s, addr = server.accept()
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[fake_sender] client connected from {addr[0]}:{addr[1]}")
        slot.replace(s)
        threading.Thread(target=control_reader, args=(slot, s, settings), daemon=True).start()


def make_pattern(width: int, height: int, n: int, camera: str) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = x[None, :]          # blue ramp left->right
    img[:, :, 1] = y[:, None]          # green ramp top->bottom
    img[:, :, 2] = 96
    bar_w = max(8, width // 16)
    pos = (n * max(4, width // 120)) % (width + bar_w) - bar_w
    cv2.rectangle(img, (pos, 0), (pos + bar_w, height), (255, 255, 255), -1)
    scale = max(0.6, width / 900)
    thick = max(1, int(scale * 2))
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    lines = ["iPadCam fake sender", ts, f"frame {n}  {width}x{height}  cam={camera}"]
    for i, text in enumerate(lines):
        org = (int(30 * scale), int((60 + i * 50) * scale))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    # Arrow pointing up so you can check orientation.
    cx, cy = width - int(80 * scale), height // 2
    cv2.arrowedLine(img, (cx, cy + int(60 * scale)), (cx, cy - int(60 * scale)), (0, 0, 255), thick * 3, tipLength=0.4)
    cv2.putText(img, "UP", (cx - int(25 * scale), cy + int(100 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), thick, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Fake iPad that streams the iPadCam protocol on localhost.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--source", choices=["pattern", "webcam"], default="pattern")
    ap.add_argument("--cam-index", type=int, default=0, help="webcam index for --source webcam")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--quality", type=float, default=0.7)
    args = ap.parse_args()

    settings = Settings(args.width, args.height, args.fps, args.quality, "back")
    slot = ClientSlot()

    cap = None
    if args.source == "webcam":
        cap = cv2.VideoCapture(args.cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            raise SystemExit(f"Could not open webcam index {args.cam_index}. Try --cam-index 1.")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind((args.host, args.port))
    server.listen(2)
    print(f"[fake_sender] serving {args.source} on {args.host}:{args.port}  (Ctrl+C to stop)")
    threading.Thread(target=accept_loop, args=(server, slot, settings), daemon=True).start()

    n = 0
    sent = 0
    last_report = time.monotonic()
    next_t = time.monotonic()
    try:
        while True:
            width, height, fps, quality, camera = settings.snapshot()
            next_t += 1.0 / fps
            if cap is not None:
                ok, img = cap.read()
                if not ok:
                    img = make_pattern(width, height, n, camera)
                elif img.shape[1] != width or img.shape[0] != height:
                    img = cv2.resize(img, (width, height))
            else:
                img = make_pattern(width, height, n, camera)
            n += 1

            s = slot.get()
            if s is not None:
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality * 100)])
                if ok:
                    try:
                        s.sendall(encode_frame(jpg.tobytes()))
                        sent += 1
                    except OSError:
                        print("[fake_sender] client disconnected")
                        slot.drop(s)

            now = time.monotonic()
            if now - last_report >= 5:
                if slot.get() is not None:
                    print(f"[fake_sender] sending {sent / (now - last_report):.1f} fps at {width}x{height}")
                else:
                    print("[fake_sender] waiting for receiver...")
                sent = 0
                last_report = now
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
