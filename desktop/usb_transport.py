"""Open a TCP connection to a port on the iPad over USB (usbmuxd).

Uses pymobiledevice3's usbmux module in-process. The API has changed between
pymobiledevice3 releases (some versions are sync, newer ones may be async), so
this module probes for what is available instead of assuming one shape.
"""

from __future__ import annotations

import asyncio
import inspect
import socket


class UsbError(Exception):
    """Raised with a user-facing, actionable message."""


def _run(value):
    """Resolve a value that may be a coroutine (async pymobiledevice3 API)."""
    if inspect.isawaitable(value):
        # A selector loop (not Windows' default Proactor/IOCP loop), so the
        # returned socket can be switched back to plain blocking use.
        loop = asyncio.SelectorEventLoop()
        try:
            return loop.run_until_complete(_await(value))
        finally:
            loop.close()
    return value


async def _await(aw):
    return await aw


def _import_usbmux():
    try:
        from pymobiledevice3 import usbmux  # type: ignore
    except ImportError as e:
        raise UsbError(
            "pymobiledevice3 is not installed. Run run.bat, or: pip install pymobiledevice3"
        ) from e
    return usbmux


def _is_usb(dev) -> bool:
    ct = getattr(dev, "connection_type", None)
    return ct is None or str(ct).upper() in ("USB", "CONNECTIONTYPE.USB")


def list_usb_devices() -> list:
    usbmux = _import_usbmux()
    try:
        devices = _run(usbmux.list_devices())
    except (ConnectionRefusedError, FileNotFoundError, OSError) as e:
        raise UsbError(
            "Cannot reach the Apple Mobile Device Service (usbmuxd). "
            "Install 'Apple Devices' from the Microsoft Store (or iTunes) and make sure it has run once."
        ) from e
    except Exception as e:  # pymobiledevice3 raises its own exception types
        name = type(e).__name__
        if "Connection" in name or "Mux" in name:
            raise UsbError(
                "Cannot reach the Apple Mobile Device Service (usbmuxd). "
                "Install 'Apple Devices' from the Microsoft Store (or iTunes)."
            ) from e
        raise
    return [d for d in devices if _is_usb(d)]


def connect(port: int, udid: str | None = None, timeout: float = 5.0) -> tuple[socket.socket, str]:
    """Return (socket, udid) connected to `port` on the iPad over USB."""
    devices = list_usb_devices()
    if udid:
        devices = [d for d in devices if getattr(d, "serial", None) == udid]
    if not devices:
        if udid:
            raise UsbError(f"iPad {udid} not found over USB. Plug it in and tap 'Trust' on the iPad.")
        raise UsbError("No iPad found over USB. Plug in the cable, unlock the iPad and tap 'Trust'.")

    dev = devices[0]
    serial = getattr(dev, "serial", "?")
    try:
        sock = _run(dev.connect(port))
    except Exception as e:
        raise UsbError(
            f"iPad found ({serial}) but port {port} refused the connection. Open the iPadCam app on the iPad."
        ) from e

    if not isinstance(sock, socket.socket):
        # Some versions wrap the socket; dig out the raw one.
        raw = getattr(sock, "sock", None) or getattr(sock, "_sock", None)
        if isinstance(raw, socket.socket):
            sock = raw
        else:
            raise UsbError(f"Unsupported pymobiledevice3 version: connect() returned {type(sock).__name__}")

    sock.setblocking(True)
    sock.settimeout(timeout)
    return sock, serial
