"""iPadCam receiver: gets JPEG frames from the iPad (over USB or TCP) and
feeds them to the OBS Virtual Camera so Zoom / Meet / Teams can use them.

    python receiver.py                         # USB (default)
    python receiver.py --transport tcp         # 127.0.0.1:5000 (fake_sender or usbmux forward)
    python receiver.py --preview               # also show an OpenCV window
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time

import cv2
import numpy as np

from protocol import DEFAULT_PORT, ProtocolError, encode_control, read_frame

STALE_AFTER = 2.0       # seconds without frames before showing the waiting screen
READ_TIMEOUT = 5.0      # socket timeout; no frame within this -> reconnect
BACKOFF_MIN, BACKOFF_MAX = 0.5, 3.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class FrameBox:
    """Latest decoded frame, shared between the network thread and the main loop."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.stamp = 0.0
        self.seq = 0
        self.connected = False
        self.status = "Waiting for iPad..."

    def put(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame = frame
            self.stamp = time.monotonic()
            self.seq += 1

    def get(self):
        with self.lock:
            return self.frame, self.stamp, self.seq, self.connected, self.status

    def set_state(self, connected: bool, status: str) -> None:
        with self.lock:
            self.connected = connected
            self.status = status


def open_connection(args) -> tuple[socket.socket, str]:
    if args.transport == "tcp":
        try:
            s = socket.create_connection((args.host, args.port), timeout=3)
        except OSError as e:
            raise ConnectionError(
                f"Cannot connect to {args.host}:{args.port} ({e.strerror or e}). "
                "Start fake_sender.py, or run 'pymobiledevice3 usbmux forward "
                f"{args.port} {args.port}' with iPadCam open on the iPad."
            ) from e
        s.settimeout(READ_TIMEOUT)
        return s, f"{args.host}:{args.port}"

    import usb_transport

    try:
        s, serial = usb_transport.connect(args.port, udid=args.udid, timeout=READ_TIMEOUT)
    except usb_transport.UsbError as e:
        raise ConnectionError(str(e)) from e
    return s, f"iPad {serial} (USB)"


def network_loop(args, box: FrameBox, stop: threading.Event) -> None:
    backoff = BACKOFF_MIN
    last_error = None
    while not stop.is_set():
        try:
            sock, name = open_connection(args)
        except ConnectionError as e:
            msg = str(e)
            if msg != last_error:          # don't spam the same message
                log(f"Not connected: {msg}")
                last_error = msg
            box.set_state(False, "Waiting for iPad...")
            stop.wait(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX)
            continue

        last_error = None
        log(f"Connected to {name}")
        box.set_state(True, "Connected")
        try:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            # D7/D8: tell the device what we want.
            ctrl = dict(cmd="config", width=args.width, height=args.height, fps=args.fps, quality=args.quality)
            if args.camera:
                ctrl["camera"] = args.camera
            try:
                sock.sendall(encode_control(**ctrl))
            except OSError:
                pass

            got_frame = False
            count, t0 = 0, time.monotonic()
            while not stop.is_set():
                jpeg = read_frame(sock)
                img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue  # corrupt JPEG: skip it
                if not got_frame:
                    log(f"First frame: {img.shape[1]}x{img.shape[0]}")
                    got_frame = True
                backoff = BACKOFF_MIN
                box.put(img)
                count += 1
                now = time.monotonic()
                if now - t0 >= 5:
                    log(f"Receiving {count / (now - t0):.1f} fps ({img.shape[1]}x{img.shape[0]}, {len(jpeg) // 1024} KB/frame)")
                    count, t0 = 0, now
        except socket.timeout:
            log("No frames for 5 s (is iPadCam in the foreground on the iPad?). Reconnecting...")
        except ProtocolError as e:
            log(f"Protocol error: {e}. Reconnecting...")
        except (ConnectionError, OSError) as e:
            log(f"Connection lost: {e}. Reconnecting...")
        finally:
            try:
                sock.close()
            except OSError:
                pass
            box.set_state(False, "Waiting for iPad...")
        stop.wait(backoff)
        backoff = min(backoff * 2, BACKOFF_MAX)


def make_waiting_frame(width: int, height: int, text: str) -> np.ndarray:
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    scale = max(0.6, width / 900)
    thick = max(1, int(scale * 2))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.4, thick)
    cv2.putText(img, text, ((width - tw) // 2, (height + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 1.4, (220, 220, 220), thick, cv2.LINE_AA)
    sub = "Plug in the iPad and open iPadCam"
    (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, max(1, thick - 1))
    cv2.putText(img, sub, ((width - sw) // 2, (height + th) // 2 + int(50 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.7, (150, 150, 150), max(1, thick - 1), cv2.LINE_AA)
    return img


def fit(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize keeping the aspect ratio, letterboxing with black if needed."""
    h, w = img.shape[:2]
    if w == width and h == height:
        return img
    s = min(width / w, height / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if nw == width and nh == height:
        return resized
    out = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def open_virtual_camera(args):
    try:
        import pyvirtualcam
    except ImportError:
        log("pyvirtualcam is not installed. Run run.bat, or: pip install pyvirtualcam")
        return None
    try:
        cam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=args.fps,
                                  fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
    except Exception as e:
        log(f"Could not start the virtual camera: {e}")
        log("Hint: install OBS Studio (https://obsproject.com) - you only need to install it, not run it. "
            "If OBS is open, stop its own 'Virtual Camera' first.")
        return None
    log(f"Virtual camera started: '{cam.device}' {cam.width}x{cam.height} @ {cam.fps:.0f} fps")
    log("In Zoom / Meet / Teams choose 'OBS Virtual Camera'.")
    return cam


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Use an iPad as a USB webcam on Windows.")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--transport", choices=["usb", "tcp"], default="usb",
                    help="usb = talk to the iPad through usbmuxd (default); tcp = connect to --host:--port")
    ap.add_argument("--host", default="127.0.0.1", help="host for --transport tcp")
    ap.add_argument("--udid", default=None, help="pick a specific iPad when several are plugged in")
    ap.add_argument("--camera", choices=["front", "back"], default=None, help="ask the iPad to use this camera")
    ap.add_argument("--quality", type=float, default=0.7, help="JPEG quality requested from the iPad (0.1-1.0)")
    ap.add_argument("--mirror", action="store_true", help="flip the image horizontally")
    ap.add_argument("--preview", action="store_true", help="show an OpenCV preview window")
    ap.add_argument("--no-vcam", action="store_true", help="don't start the virtual camera (preview only)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.quality = min(1.0, max(0.1, args.quality))
    log(f"iPadCam receiver: transport={args.transport} port={args.port} output={args.width}x{args.height}@{args.fps}")

    cam = None if args.no_vcam else open_virtual_camera(args)
    if cam is None and not args.preview:
        log("Nothing to output to. Install OBS Studio, or run with --preview to just watch the stream.")
        return 1

    box = FrameBox()
    stop = threading.Event()
    net = threading.Thread(target=network_loop, args=(args, box, stop), daemon=True)
    net.start()

    waiting = make_waiting_frame(args.width, args.height, "Waiting for iPad...")
    period = 1.0 / args.fps
    next_t = time.monotonic()
    last_seq = -1
    out = waiting
    disp_count, disp_t0, disp_fps = 0, time.monotonic(), 0.0
    window = "iPadCam preview (q to quit)"
    try:
        while True:
            frame, stamp, seq, connected, status = box.get()
            now = time.monotonic()
            fresh = frame is not None and now - stamp < STALE_AFTER
            if fresh:
                if seq != last_seq:
                    out = fit(frame, args.width, args.height)
                    if args.mirror:
                        out = cv2.flip(out, 1)
                    last_seq = seq
                    disp_count += 1
            else:
                out = waiting

            if cam is not None:
                cam.send(out)  # BGR format, no conversion needed

            if args.preview:
                if now - disp_t0 >= 1:
                    disp_fps = disp_count / (now - disp_t0)
                    disp_count, disp_t0 = 0, now
                view = out.copy()
                label = f"{disp_fps:.1f} fps" if fresh else status
                cv2.putText(view, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        log("Stopping...")
        stop.set()
        if cam is not None:
            cam.close()
        if args.preview:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
