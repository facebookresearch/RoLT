# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unix-socket link between the LIBERO evaluator (simulator env) and the vLLM server (serving env); stdlib only.

Wire format: 8-byte big-endian header length, a UTF-8 JSON header (with ``blob_sizes``), then raw byte blobs.
"""

from __future__ import annotations

import json
import socket
import struct
import time

_LEN = struct.Struct(">Q")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return bytes(buf)


def send_msg(sock: socket.socket, header: dict, blobs=()) -> None:
    raw = json.dumps(dict(header, blob_sizes=[len(b) for b in blobs])).encode()
    sock.sendall(_LEN.pack(len(raw)) + raw + b"".join(blobs))


def recv_msg(sock: socket.socket) -> tuple[dict, list[bytes]]:
    (n,) = _LEN.unpack(_recv_exact(sock, _LEN.size))
    header = json.loads(_recv_exact(sock, n))
    blobs = [_recv_exact(sock, size) for size in header.pop("blob_sizes", [])]
    return header, blobs


class PlanClient:
    """Client side: one plan request per call (raw RGB images + instruction [+ forced start])."""

    def __init__(self, path: str) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.timings: list[dict] = []
        self.last_marks: list = []

    def _call(self, header: dict, images) -> dict:
        rgb = [im.convert("RGB") for im in images]
        header = dict(header, shapes=[[im.height, im.width] for im in rgb])
        send_msg(self.sock, header, [im.tobytes() for im in rgb])
        return recv_msg(self.sock)[0]

    def plan(self, images, instruction: str, prefix: str = "") -> str:
        """The plan text, including ``prefix`` (which the model continues). Each call's server-side timing is appended
        to ``timings``."""
        t0 = time.perf_counter()
        reply = self._call({"op": "generate", "instruction": instruction, "prefix": prefix}, images)
        self.timings.append({"round_trip_s": time.perf_counter() - t0, "seconds": reply["seconds"],
                             "first_keyframe_s": reply["first_keyframe_s"], "tokens": reply["tokens"],
                             "forced_start": bool(prefix), "runaway": reply.get("finish") == "length"})  # fmt: skip
        self.last_marks = reply.get("marks", [])
        return prefix + reply["text"]

    def prefetch(self, images) -> None:
        """Encode images that will be history frames of a later request, so that request reuses their encoder output."""
        self._call({"op": "prefetch"}, images)

    def shutdown(self) -> None:
        send_msg(self.sock, {"op": "shutdown"})
        recv_msg(self.sock)
