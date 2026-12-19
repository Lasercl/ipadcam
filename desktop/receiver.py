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

from ai_effects import EFFECT_ORDER, EFFECTS, EffectEngine
from filters import PRESET_ORDER, PRESETS, FilterEngine
from protocol import DEFAULT_PORT, ProtocolError, encode_control, read_frame

try:  # console hotkeys on Windows (work without the preview window)
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows
    msvcrt = None

HOTKEYS = """Hotkeys (in this console window, or in the preview window):
  e / r  next / previous EFFECT (cartoon, AI background, AI art...)   x  effect off
  c      capture the empty room in 3 s (for 'invisible' and 'ghost')
  , / .  custom mask smaller / bigger     ; / '  custom mask lower / higher
  k      change the cloak colour (hooded-cloak effect)
  z      ZEUS on/off: finger gun, lift your thumb = lightning (works with any effect)
  o      MAGIC ORB on/off: open hand = green orb, fold thumb in (4 fingers) = throw, fist = at camera
  f / g  next / previous filter    0  filters off      1-9  filter by number
  b / n  darker / brighter         a / d  cooler / warmer
  [ / ]  less / more smoothing     - / =  zoom out / in
  m      mirror on/off             h  show this help   q  quit"""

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
            "If OBS is open, stop its own 'Virtual Camera' first. "
            "Only one run.bat can use the camera at a time: close any other run.bat window.")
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
    ap.add_argument("--filter", choices=PRESET_ORDER, default="none",
                    help="live filter preset: " + ", ".join(PRESET_ORDER))
    ap.add_argument("--zoom", type=float, default=1.0, help="digital zoom 1.0-3.0")
    ap.add_argument("--effect", choices=EFFECT_ORDER, default="none",
                    help="fun / AI effect: " + ", ".join(EFFECT_ORDER))
    ap.add_argument("--background", default=None, help="image file for the 'bg-replace' effect")
    ap.add_argument("--list-effects", action="store_true", help="list all effects and exit")
    ap.add_argument("--zeus", action="store_true",
                    help="Zeus lightning: throw your hand and a bolt strikes (combine with any --effect)")
    ap.add_argument("--orb", action="store_true",
                    help="green magic orb: open hand = charge, 4 fingers = throw, fist = at the camera (combine with any --effect)")
    ap.add_argument("--zeus-clear-hand", action="store_true",
                    help="keep other effects' lightning (e.g. supervillain aura) off the Zeus hand")
    ap.add_argument("--zeus-debug", action="store_true",
                    help="write finger-gun measurements (numbers only, no images) to zeus_debug.log")
    ap.add_argument("--cloak-color", choices=["green", "black", "purple", "red", "blue"], default="green",
                    help="colour for the 'hooded-cloak' effect")
    ap.add_argument("--mask", default=None, help="your own mask image (PNG with transparency) for 'custom-mask'")
    ap.add_argument("--mask-scale", type=float, default=1.0, help="custom mask size, e.g. 1.2 = 20%% bigger")
    ap.add_argument("--mask-up", type=float, default=0.0, help="move the custom mask up (+) or down (-)")
    return ap.parse_args(argv)


def handle_key(key: int, engine: FilterEngine, state: dict, effects: EffectEngine | None = None) -> bool:
    """Apply one hotkey. Returns False when the user wants to quit."""
    if key < 0:
        return True
    ch = chr(key).lower() if key < 256 else ""
    before = engine.settings
    if ch in ("q", "\x1b"):
        return False
    if effects is not None and ch == "o":
        log("Magic orb: " + ("ON - open your hand!" if effects.toggle_orb() else "off"))
        state["dirty"] = True
        return True
    if effects is not None and ch == "z":
        log("Zeus lightning: " + ("ON - throw your hand fast!" if effects.toggle_zeus() else "off"))
        state["dirty"] = True
        return True
    if effects is not None and ch == "k":
        log(f"Cloak colour: {effects.cloak.next_color()}")
        state["dirty"] = True
        return True
    if effects is not None and ch in (",", ".", ";", "'"):
        msg = effects.adjust_mask(scale={",": -0.05, ".": 0.05}.get(ch, 0.0),
                                  up={";": -0.05, "'": 0.05}.get(ch, 0.0))
        log(msg or "No custom mask loaded (start with --mask yourmask.png)")
        state["dirty"] = True
        return True
    if effects is not None and ch in ("e", "r", "x", "c"):
        if ch == "c":
            effects.capture_background()
        else:
            effects.set("none") if ch == "x" else effects.step(+1 if ch == "e" else -1)
            log(f"Effect: {effects.describe()}")
        state["dirty"] = True
        return True
    elif ch == "f":
        engine.next_preset(+1)
    elif ch == "g":
        engine.next_preset(-1)
    elif ch == "0":
        engine.set_preset("none")
    elif ch.isdigit():
        i = int(ch)
        if i < len(PRESET_ORDER):
            engine.set_preset(PRESET_ORDER[i])
    elif ch == "b":
        engine.adjust(brightness=-5)
    elif ch == "n":
        engine.adjust(brightness=+5)
    elif ch == "a":
        engine.adjust(warmth=-5)
    elif ch == "d":
        engine.adjust(warmth=+5)
    elif ch == "[":
        engine.adjust(smooth=-1)
    elif ch == "]":
        engine.adjust(smooth=+1)
    elif ch == "-":
        engine.adjust(zoom=-0.25)
    elif ch in ("=", "+"):
        engine.adjust(zoom=+0.25)
    elif ch == "m":
        state["mirror"] = not state["mirror"]
        log(f"Mirror {'on' if state['mirror'] else 'off'}")
    elif ch == "h":
        print(HOTKEYS, flush=True)
    if engine.settings != before:
        state["dirty"] = True
        log(f"Filter: {engine.describe()}")
    elif ch == "m":
        state["dirty"] = True
    return True


def read_console_key() -> int:
    if msvcrt is None or not msvcrt.kbhit():
        return -1
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):  # arrow / function keys: ignore
        msvcrt.getwch()
        return -1
    return ord(ch)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_effects:
        for name in EFFECT_ORDER:
            print(f"  {name:18s} {EFFECTS[name][1]}")
        return 0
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

    engine = FilterEngine(PRESETS[args.filter])
    if args.zoom != 1.0:
        engine.adjust(zoom=args.zoom - 1.0)
    if args.mask and args.effect == "none":
        args.effect = "custom-mask"
    effects = EffectEngine(args.effect, background=args.background, log=log,
                           mask=args.mask, mask_scale=args.mask_scale, mask_up=args.mask_up,
                           cloak_color=args.cloak_color)
    state = {"mirror": args.mirror, "dirty": False}
    effects.zeus_clear_hand = args.zeus_clear_hand
    if args.zeus_debug:
        import os
        effects.zeus_debug = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zeus_debug.log")
        log(f"Zeus diagnostics -> {effects.zeus_debug}")
    if args.zeus:
        effects.toggle_zeus()
    if args.orb:
        effects.toggle_orb()
    log(f"Effect: {effects.describe()}" + ("  + ZEUS lightning" if effects.zeus_on else ""))
    log(f"Filter: {engine.describe()}")
    print(HOTKEYS, flush=True)

    waiting = make_waiting_frame(args.width, args.height, "Waiting for iPad...")
    period = 1.0 / args.fps
    next_t = time.monotonic()
    last_seq = -1
    out = waiting
    disp_count, disp_t0, disp_fps = 0, time.monotonic(), 0.0
    window = "iPadCam preview (q to quit)"
    try:
        while True:
            if not handle_key(read_console_key(), engine, state, effects):
                break
            frame, stamp, seq, connected, status = box.get()
            now = time.monotonic()
            fresh = frame is not None and now - stamp < STALE_AFTER
            if fresh:
                if seq != last_seq or state["dirty"]:
                    out = engine.apply(effects.apply(fit(frame, args.width, args.height)))
                    if state["mirror"]:
                        out = cv2.flip(out, 1)
                    if seq != last_seq:
                        disp_count += 1
                    last_seq = seq
                    state["dirty"] = False
            else:
                out = waiting

            if cam is not None:
                cam.send(out)  # BGR format, no conversion needed

            if args.preview:
                if now - disp_t0 >= 1:
                    disp_fps = disp_count / (now - disp_t0)
                    disp_count, disp_t0 = 0, now
                view = out.copy()
                label = f"{disp_fps:.1f} fps  [{effects.name} / {engine.describe()}]" if fresh else status
                cv2.putText(view, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow(window, view)
                key = cv2.waitKey(1)
                if key >= 0 and not handle_key(key & 0xFF, engine, state, effects):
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
