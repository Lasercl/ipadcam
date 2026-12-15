"""iPadCam wire protocol v1 (see PRD section 5).

Device -> laptop, one message per frame:
    [4 bytes]  magic  = b"IPCM"
    [4 bytes]  length = uint32 big-endian (JPEG byte count)
    [N bytes]  JPEG data

Laptop -> device (optional control channel):
    one UTF-8 JSON object per line, terminated by "\\n".
"""

from __future__ import annotations

import json
import socket
import struct

MAGIC = b"IPCM"
HEADER = struct.Struct(">4sI")
MAX_FRAME_SIZE = 4 * 1024 * 1024  # 4 MB
DEFAULT_PORT = 5000


class ProtocolError(Exception):
    """Bad magic or oversized frame. The caller should drop the connection."""


def encode_frame(jpeg: bytes) -> bytes:
    """Build one framed message (header + payload)."""
    if len(jpeg) > MAX_FRAME_SIZE:
        raise ValueError(f"frame too large: {len(jpeg)} bytes")
    return HEADER.pack(MAGIC, len(jpeg)) + jpeg


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes or raise ConnectionError if the peer closes."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("connection closed by peer")
        got += r
    return bytes(buf)


def read_frame(sock: socket.socket) -> bytes:
    """Read one frame and return its JPEG bytes."""
    magic, length = HEADER.unpack(recv_exact(sock, HEADER.size))
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if length == 0 or length > MAX_FRAME_SIZE:
        raise ProtocolError(f"bad frame length {length}")
    return recv_exact(sock, length)


def encode_control(**fields) -> bytes:
    """Encode one control message as a JSON line."""
    return (json.dumps(fields, separators=(",", ":")) + "\n").encode("utf-8")


class ControlLineReader:
    """Splits an incoming byte stream into JSON control objects."""

    MAX_BUFFER = 64 * 1024

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[dict]:
        self._buf.extend(data)
        out: list[dict] = []
        while True:
            i = self._buf.find(b"\n")
            if i < 0:
                break
            line = bytes(self._buf[:i]).strip()
            del self._buf[: i + 1]
            if not line:
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(obj, dict):
                out.append(obj)
        if len(self._buf) > self.MAX_BUFFER:
            self._buf.clear()
        return out
