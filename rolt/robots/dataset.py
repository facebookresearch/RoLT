# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training samples for RoboTwin / GR-1: images of the current frame (plus history) from the raw LeRobot videos, and the
plan of the next ``horizon`` control steps written from a pack built by ``scripts/prepare_{robotwin,gr1}.py``.

Pack layout: ``meta.json`` (datasets, cameras, fps, spec, tasks), ``episodes.npz`` (offset, length, ds_id, ep_index,
task_id per episode) and one float32 ``<part>_<field>.npy`` (all episodes concatenated) per plan signal, plus
``state_<part>.npy`` (measured joints) for GR-1.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import TrainerCallback

from . import plan
from .embodiments import Embodiment

logger: logging.Logger = logging.getLogger(__name__)

FIELDS = {"joints": "joints", "grip": "grip", "level": "level"}
SAMPLE_TIMEOUT_S = 120
SAMPLER_SEED = 0


def decode_frames(path: str, ts: Sequence[int], fps: float) -> list[np.ndarray]:
    """RGB frames ``ts`` of one mp4 in a single pass: seek to the keyframe before the earliest, decode forward."""
    import av

    order = sorted(range(len(ts)), key=lambda i: ts[i])
    thr = [ts[i] / fps - 0.5 / fps for i in order]
    out: list[Optional[np.ndarray]] = [None] * len(ts)
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(thr[0], 0) / s.time_base), stream=s, backward=True, any_frame=False)
        k, last = 0, None
        for f in c.decode(s):
            last = f
            while k < len(order) and f.pts is not None and float(f.pts * s.time_base) >= thr[k]:
                out[order[k]] = f.to_ndarray(format="rgb24")
                k += 1
            if k == len(order):
                break
        if last is None:
            raise RuntimeError(f"no frame decoded from {path} at t={list(ts)}")
        for i in range(len(out)):
            if out[i] is None:
                out[i] = last.to_ndarray(format="rgb24")
    return out


def resize_frames(frames: Sequence[np.ndarray], size: int) -> list[np.ndarray]:
    """uint8 (H, W, 3) frames -> (size, size, 3) uint8: bilinear without antialiasing in float, truncated to uint8."""
    t = torch.from_numpy(np.ascontiguousarray(np.stack(frames)[None].astype(np.float32))).permute(0, 1, 4, 2, 3)
    shape = t.shape
    t = t.reshape(-1, *shape[-3:])
    if t.shape[-2] != size or t.shape[-1] != size:
        t = torch.nn.functional.interpolate(t.float(), size=(size, size), mode="bilinear", align_corners=False)
    t = t.reshape(*shape[:-2], size, size).permute(0, 1, 3, 4, 2)
    return [np.asarray(f).astype(np.uint8) for f in t.numpy()[0]]


class _TimeLimit:
    """SIGALRM limit for one sample (DataLoader workers run __getitem__ in their main thread); no-op elsewhere."""

    def __enter__(self):
        self.active = threading.current_thread() is threading.main_thread()
        if self.active:

            def _raise(signum, frame):
                raise TimeoutError(f"sample took more than {SAMPLE_TIMEOUT_S} s")

            self.prev = signal.signal(signal.SIGALRM, _raise)
            signal.alarm(SAMPLE_TIMEOUT_S)
        return self

    def __exit__(self, *exc):
        if self.active:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self.prev)
        return False


class RoltDataset(torch.utils.data.Dataset):
    """Map-style dataset; index ``i`` maps deterministically to a frame, so any sampler reproduces the draws.

    ``sampling``: ``frames`` (uniform over frames) or ``per_dataset`` (a source dataset uniformly, then an episode, then
    a frame). ``sampler``: ``legacy`` draws each index independently, seeded by (0, i), with replacement; ``stratified``
    gives each source a block of indices and walks a fixed permutation of its frames.
    """

    def __init__(
        self,
        emb: Embodiment,
        pack_dir: str,
        video_root: str,
        sampling: str = "frames",
        sampler: str = "legacy",
        forced_start_max: int = 0,
        forced_start_prob: float = 0.5,
    ) -> None:
        if sampling not in ("frames", "per_dataset") or sampler not in ("legacy", "stratified"):
            raise ValueError(f"unknown sampling {sampling!r} / sampler {sampler!r}")
        self.emb, self.video_root = emb, video_root.rstrip("/")
        self.sampling, self.sampler = sampling, sampler
        self.forced_start_max, self.forced_start_prob = int(forced_start_max), float(forced_start_prob)
        with open(os.path.join(pack_dir, "meta.json")) as f:
            self.meta = json.load(f)
        if self.meta["spec"] != emb.spec or float(self.meta["fps"]) != emb.fps or self.meta["cameras"] != emb.cameras:
            raise ValueError(f"{pack_dir} is not a {emb.name} pack")
        ep = np.load(os.path.join(pack_dir, "episodes.npz"))
        self.ep_offset = ep["offset"].astype(np.int64)
        self.ep_len = ep["length"].astype(np.int64)
        self.ep_ds = ep["ds_id"].astype(np.int64)
        self.ep_index = ep["ep_index"].astype(np.int64)
        self.ep_task = ep["task_id"].astype(np.int64)
        self.arrays = {
            f"{p['name']}_{FIELDS[t]}": np.load(os.path.join(pack_dir, f"{p['name']}_{FIELDS[t]}.npy"), mmap_mode="r")
            for p in emb.spec
            for t in p["types"]
        }
        self.state = {}
        if emb.joints_anchor == "state":
            self.state = {
                p["name"]: np.load(os.path.join(pack_dir, f"state_{p['name']}.npy"), mmap_mode="r")
                for p in emb.spec
                if "joints" in p["types"]
            }
        self.cum = np.concatenate([[0], np.cumsum(np.maximum(self.ep_len - 1, 0))])
        self.total = int(self.cum[-1])
        if sampling == "per_dataset":
            usable = np.flatnonzero(self.ep_len > 1)
            self.sources = [usable[self.ep_ds[usable] == ds] for ds in np.unique(self.ep_ds[usable])]
        else:
            self.sources = [None]
        src_p = np.full(len(self.sources), 1.0) / len(self.sources)
        self.cdf = np.cumsum(src_p)
        if sampler == "stratified":
            self._init_stratified(src_p)
        logger.info("RoltDataset %s: %d episodes, %d samples, %s / %s sampling over %d source(s)", emb.name,
                    len(self.ep_len), self.total, sampling, sampler, len(self.sources))  # fmt: skip

    def __len__(self) -> int:
        return self.total

    # ------------------------------------------------------------------ index -> (episode, step)

    def _locate(self, idx: int) -> tuple[int, int]:
        e = int(np.searchsorted(self.cum, idx, side="right") - 1)
        return e, int(idx - self.cum[e])

    def _init_stratified(self, src_p: np.ndarray) -> None:
        self.src_cum = [
            None if eps is None else np.concatenate([[0], np.cumsum(np.maximum(self.ep_len[eps] - 1, 0))])
            for eps in self.sources
        ]
        self.src_n = np.array([self.total if c is None else int(c[-1]) for c in self.src_cum], dtype=np.int64)
        quota = self.total * src_p
        c = np.floor(quota).astype(np.int64)
        c[np.argsort(-(quota - c))[: self.total - int(c.sum())]] += 1
        self.src_quota = c
        self.src_off = np.concatenate([[0], np.cumsum(c)])
        self._perms: dict[int, np.ndarray] = {}
        # the pass (epoch) number, shared with DataLoader workers
        self._pass = torch.zeros(1, dtype=torch.int64).share_memory_()

    def set_pass(self, p: int) -> None:
        if self.sampler == "stratified":
            self._pass[0] = int(p)

    def _pick_stratified(self, idx: int) -> tuple[int, int]:
        idx %= self.total
        s = int(np.searchsorted(self.src_off, idx, side="right") - 1)
        perm = self._perms.get(s)
        if perm is None:
            n = int(self.src_n[s])
            perm = np.random.default_rng((SAMPLER_SEED, s)).permutation(n).astype(np.int32 if n < 2**31 else np.int64)
            self._perms[s] = perm
        f = int(perm[(idx - int(self.src_off[s]) + int(self._pass[0]) * int(self.src_quota[s])) % len(perm)])
        eps = self.sources[s]
        if eps is None:
            return self._locate(f)
        cum = self.src_cum[s]
        i = int(np.searchsorted(cum, f, side="right") - 1)
        return int(eps[i]), int(f - cum[i])

    def _pick(self, idx: int) -> tuple[int, int]:
        if self.sampler == "stratified":
            return self._pick_stratified(idx)
        rng = np.random.default_rng((SAMPLER_SEED, int(idx)))
        s = min(int(np.searchsorted(self.cdf, rng.random(), side="right")), len(self.cdf) - 1)
        if self.sampling == "per_dataset":
            eps = self.sources[s]
            e = int(eps[rng.integers(0, len(eps))])
            return e, int(rng.integers(0, int(self.ep_len[e]) - 1))
        return self._locate(int(rng.integers(0, self.total)))

    def __getitem__(self, idx: int) -> dict:
        e, t = self._pick(idx)
        for attempt in range(8):
            try:
                with _TimeLimit():
                    return self.item(e, t)
            except Exception as ex:  # noqa: BLE001 - a corrupt or hanging video must not kill a multi-day run
                logger.warning("skipping episode %d step %d (%s: %s)", e, t, type(ex).__name__, ex)
                # deterministic replacement, so every rank / restart draws the same substitute
                e, t = self._pick(idx + (attempt + 1) * 1_000_003_141)
        raise RuntimeError(f"8 consecutive unreadable samples starting at index {idx}")

    # ------------------------------------------------------------------ targets

    def chunk_parts(self, e: int, t: int) -> dict[str, np.ndarray]:
        """Signals of frames t .. t + horizon (fewer at the episode end); frame 0 is the plan's anchor."""
        a = self.ep_offset[e] + t
        b = self.ep_offset[e] + min(int(self.ep_len[e]), t + self.emb.horizon + 1)
        out = {k: np.asarray(v[a:b], dtype=np.float64) for k, v in self.arrays.items()}
        for k in out:
            if k.endswith("_joints"):
                if self.state:
                    out[k][0] = self.state[k[: -len("_joints")]][a]
                if self.emb.joints_relative:
                    out[k] = out[k] - out[k][:1]
        return out

    def action_text(self, e: int, t: int) -> str:
        return plan.encode(self.chunk_parts(e, t), self.emb.spec, self.emb.tau)

    def forced_start_text(self, e: int, t: int, k: int) -> tuple[Optional[str], Optional[str]]:
        """(forced start, target): the target has a keyframe forced at step k, so it begins with the stand-alone plan of
        steps 0..k plus '; ' (what the plan-ahead policy sends). (None, None) if the chunk is too short."""
        parts = self.chunk_parts(e, t)
        if k >= len(next(iter(parts.values()))) - 1:
            return None, None
        target = plan.encode(parts, self.emb.spec, self.emb.tau, forced=(k,))
        prefix = plan.encode({n: v[: k + 1] for n, v in parts.items()}, self.emb.spec, self.emb.tau) + "; "
        return (prefix, target) if target.startswith(prefix) else (None, None)

    # ------------------------------------------------------------------ images

    def _video_path(self, e: int, cam: str) -> str:
        ds = self.meta["datasets"][int(self.ep_ds[e])]
        ep = int(self.ep_index[e])
        # dataset names are "<FAMILY>__<path under the LeRobot root, '/' -> '__'>"
        rel = os.path.join(*ds["name"].split("__")[1:])
        chunk = f"chunk-{ep // int(ds['chunks_size']):03d}"
        return os.path.join(self.video_root, rel, "videos", chunk, cam, f"episode_{ep:06d}.mp4")

    def images(self, e: int, t: int) -> list[Image.Image]:
        """History frames history_stride steps apart (clamped at the episode start), oldest first, cameras in order."""
        emb = self.emb
        ts = [max(0, t - h * emb.history_stride) for h in range(emb.history - 1, -1, -1)]
        per_cam = {c: decode_frames(self._video_path(e, c), ts, emb.fps) for c in emb.cameras}
        frames = [per_cam[c][i] for i in range(len(ts)) for c in emb.cameras]
        h = min(f.shape[0] for f in frames)
        frames = [np.asarray(Image.fromarray(f).resize((int(round(f.shape[1] * h / f.shape[0])), h)))
                  if f.shape[0] != h else f for f in frames]  # fmt: skip
        if len({f.shape[1] for f in frames}) > 1:
            w = min(f.shape[1] for f in frames)
            frames = [np.asarray(Image.fromarray(f).resize((w, h))) for f in frames]
        return [Image.fromarray(f) for f in resize_frames(frames, emb.img_size)]

    # ------------------------------------------------------------------ samples

    def item(self, e: int, t: int) -> dict:
        images = self.images(e, t)
        instruction = self.meta["tasks"][int(self.ep_task[e])]
        action_text = self.action_text(e, t)
        action_prefix = None
        if self.forced_start_max and t > 0 and np.random.random() < self.forced_start_prob:
            action_prefix, forced = self.forced_start_text(e, t, int(np.random.randint(1, self.forced_start_max + 1)))
            if action_prefix:
                action_text = forced
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.emb.system_prompt}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": instruction}]},
            {"role": "assistant", "content": [{"type": "text", "text": action_text}]},
        ]
        out = {"messages": messages, "images": images, "action_text": action_text, "instruction": instruction}
        if action_prefix:
            out["action_prefix"] = action_prefix
        return out


class PassCallback(TrainerCallback):
    """Tell a stratified dataset which pass (epoch) starts, so later passes walk on to new frames."""

    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kwargs):
        ds = getattr(train_dataloader, "dataset", None)
        ds = getattr(ds, "dataset", ds)
        if hasattr(ds, "set_pass"):
            ds.set_pass(int(np.floor(state.epoch or 0)))
        return control
