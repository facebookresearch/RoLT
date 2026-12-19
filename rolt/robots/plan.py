# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoLT plan text for joint-space robots: keyframe encoder, parser, decoders and the generation grammar.

A plan is the initial gripper / hand-level words, then keyframes ``dt | block | block ...`` separated by ``; ``, one block
per part: integer joint angles in degrees (``=`` when unchanged since the previous keyframe), a gripper part may end with
``open`` / ``close`` where it switches, and a level part is ``=`` or a level word.
"""

from __future__ import annotations

import numpy as np

ROT_PER_MM = 0.5
WORD = {-1: "open", 1: "close"}
GRIP = {"open": -1.0, "close": 1.0}
LEVELS = ("open", "close", "idle")
LEVEL = {w: i for i, w in enumerate(LEVELS)}


def signals(parts: dict, spec: list[dict]) -> dict:
    """Per-part values in plan units: joints rad -> deg, grip +1 closed / -1 open, level index."""
    out = {}
    for p in spec:
        n = p["name"]
        if "grip" in p["types"]:
            out[f"{n}.grip"] = np.where(np.asarray(parts[f"{n}_grip"]) > 0, 1, -1)
        if "joints" in p["types"]:
            out[f"{n}.joints"] = np.rad2deg(np.asarray(parts[f"{n}_joints"]))
        if "level" in p["types"]:
            out[f"{n}.level"] = np.rint(np.asarray(parts[f"{n}_level"])).astype(int)
    return out


def _segment_error(groups: list, a: int, b: int) -> np.ndarray:
    w = ((np.arange(a, b + 1) - a) / (b - a))[:, None]
    err = np.zeros(b - a + 1)
    for ys in groups:
        d = ys[a : b + 1] - (ys[a] + (ys[b] - ys[a]) * w)
        err = np.maximum(err, np.abs(d).max(axis=1))
    return err


def _switches(sig: dict, T: int) -> set[int]:
    out = set()
    for k, g in sig.items():
        if k.endswith((".grip", ".level")):
            out |= {i for i in range(1, T) if g[i] != g[i - 1]}
    return out


def keyframes(sig: dict, tau: float, forced: tuple = ()) -> list[int]:
    """Ramer-Douglas-Peucker keyframes on one timeline shared by all parts (error = max over joints, in units of
    tau * 0.5 degrees), always keeping the first and last step, every gripper / level switch and ``forced``."""
    T = len(next(iter(sig.values())))
    cuts = sorted({0, T - 1, *[s for s in _switches(sig, T) if 0 < s < T - 1], *[int(f) for f in forced if 0 < f < T - 1]})
    keep = set(cuts)
    groups = [v / (tau * ROT_PER_MM) for k, v in sig.items() if k.endswith(".joints")]
    for a, b in zip(cuts[:-1], cuts[1:]):
        stack = [(a, b)]
        while stack:
            a2, b2 = stack.pop()
            if b2 - a2 < 2:
                continue
            e = _segment_error(groups, a2, b2)
            i = int(np.argmax(e))
            if e[i] > 1.0:
                keep.add(a2 + i)
                stack += [(a2, a2 + i), (a2 + i, b2)]
    return sorted(keep)


def _ints(x: np.ndarray) -> list[int]:
    return [int(v) for v in np.rint(x).astype(int)]


def _worded(p: dict) -> str | None:
    return "grip" if "grip" in p["types"] else "level" if "level" in p["types"] else None


def _word(p: dict, sig: dict, i: int) -> str:
    v = int(sig[f"{p['name']}.{_worded(p)}"][i])
    return WORD[v] if _worded(p) == "grip" else LEVELS[v]


def _block(p: dict, sig: dict, i: int, prev_i: int, switched: dict) -> str:
    n = p["name"]
    nums = _ints(sig[f"{n}.joints"][i]) if "joints" in p["types"] else []
    word = _word(p, sig, i) if switched.get(n) else None
    same = "joints" not in p["types"] or nums == _ints(sig[f"{n}.joints"][prev_i])
    if same and word is None:
        return "="
    s = " ".join(str(v) for v in nums)
    if word is not None:
        s += f" {word}"
    return s.strip()


def encode(parts: dict, spec: list[dict], tau: float, forced: tuple = ()) -> str:
    """Per-step signals (``<part>_joints`` rad, ``<part>_grip`` +1 closed, ``<part>_level``) of frames 0..T-1 -> plan."""
    sig = signals(parts, spec)
    idx = keyframes(sig, tau, forced)
    worded = [p for p in spec if _worded(p)]
    kfs = []
    for k in range(1, len(idx)):
        i, j = idx[k], idx[k - 1]
        switched = {p["name"]: sig[f"{p['name']}.{_worded(p)}"][i] != sig[f"{p['name']}.{_worded(p)}"][i - 1]
                    for p in worded}  # fmt: skip
        kfs.append(f"{i - j} | " + " | ".join(_block(p, sig, i, j, switched) for p in spec))
    initial = [_word(p, sig, idx[0]) for p in worded]
    return "; ".join(([" ".join(initial)] if initial else []) + kfs)


def _parse_block(p: dict, s: str, prev: dict) -> tuple[dict, float | None]:
    if s == "=":
        return dict(prev), None
    toks = s.split()
    sw = None
    if "level" in p["types"]:
        if toks and toks[-1] in LEVEL:
            sw = LEVEL[toks.pop()]
    elif toks and toks[-1] in GRIP:
        sw = GRIP[toks.pop()]
    nums = np.array([float(x) for x in toks])
    return ({"joints": nums} if "joints" in p["types"] else {}), sw


def parse(body: str, spec: list[dict]) -> tuple[dict, list]:
    """(initial word value per worded part, [(dt, {part: values}, {part: switch})])."""
    worded = [p for p in spec if _worded(p)]
    chunks = [c.strip() for c in body.split(";") if c.strip()]
    init = {}
    if worded:
        init = {p["name"]: (GRIP[w] if _worded(p) == "grip" else LEVEL[w]) for p, w in zip(worded, chunks[0].split())}
        chunks = chunks[1:]
    kfs = []
    prev = {p["name"]: {} for p in spec}
    for c in chunks:
        segs = [s.strip() for s in c.split("|")]
        vals, sws = {}, {}
        for p, s in zip(spec, segs[1:]):
            vals[p["name"]], sws[p["name"]] = _parse_block(p, s, prev[p["name"]])
        prev = vals
        kfs.append((int(segs[0]), vals, sws))
    return init, kfs


def _longest_prefix(body: str, fn):
    """fn on the longest prefix of whole keyframes that parses (generation can stop inside a keyframe)."""
    chunks = body.split(";")
    for n in range(len(chunks), 0, -1):
        try:
            return fn(";".join(chunks[:n]))
        except (ValueError, IndexError, KeyError):
            continue
    raise ValueError("unparseable plan")


def _rows(body: str, spec: list[dict], start: dict, horizon: int) -> np.ndarray:
    init, kfs = parse(body, spec)
    times = np.cumsum([0] + [int(dt) for dt, _, _ in kfs])
    tq = np.arange(1, horizon + 1)
    cols = []
    for p in spec:
        n = p["name"]
        for t in p["types"]:
            key = f"{n}.{t}"
            if t in ("grip", "level"):
                g = np.full(len(times), float(init.get(n, start[key])))
                for k, (_, _, sw) in enumerate(kfs, 1):
                    g[k:] = sw[n] if sw.get(n) is not None else g[k - 1]
                cols.append(g[np.searchsorted(times, tq, side="right") - 1][:, None])
                continue
            prev = np.asarray(start[key], dtype=np.float64).reshape(-1)
            keys = [prev]
            for _, vals, _ in kfs:
                v = vals.get(n, {}).get(t)
                prev = prev if v is None else np.asarray(v, dtype=np.float64).reshape(-1)
                if prev.shape != keys[0].shape:
                    raise ValueError(f"{key}: expected {keys[0].size} values, got {prev.size}")
                keys.append(prev)
            keys = np.stack(keys)
            cols.append(np.stack([np.interp(tq, times, keys[:, d]) for d in range(keys.shape[1])], 1))
    return np.concatenate(cols, axis=1)


def rows(body: str, spec: list[dict], start: dict, horizon: int) -> np.ndarray:
    """Plan -> (horizon, dim) per-step values of steps 1..horizon in spec column order: joints linearly interpolated
    between keyframes from ``start`` (degrees), words held between switches, the last keyframe held past the plan end."""
    return _longest_prefix(body, lambda b: _rows(b, spec, start, horizon))


def _decode(body: str, spec: list[dict], anchors: dict) -> dict:
    init, kfs = parse(body, spec)
    steps = np.cumsum([0] + [dt for dt, _, _ in kfs]).astype(float)
    n = int(steps[-1])
    tq = np.arange(1, n + 1, dtype=float)
    out = {}
    for p in spec:
        name, a, res = p["name"], anchors[p["name"]], {}
        if "joints" in p["types"]:
            keys = [np.asarray(a["joints"]) * (180.0 / np.pi)]
            for _, v, _ in kfs:
                keys.append(v[name]["joints"] if "joints" in v[name] else keys[-1])
            keys = np.stack(keys)
            res["joints"] = np.stack([np.interp(tq, steps, keys[:, d]) for d in range(keys.shape[1])], 1) / (180.0 / np.pi)
        if "level" in p["types"]:
            g = np.full(n, int(init.get(name, a.get("level", 0))))
            for s, (_, _, sw) in zip(steps[1:], kfs):
                if sw.get(name) is not None:
                    g[int(s) - 1 :] = sw[name]
            res["level"] = g
        out[name] = res
    return out


def decode(body: str, spec: list[dict], anchors: dict) -> dict:
    """Plan -> {part: {"joints": (n, d) rad, "level": (n,)}} for steps 1..n (n = the plan's length), joints anchored at
    ``anchors[part]["joints"]`` (rad)."""
    return _longest_prefix(body, lambda b: _decode(b, spec, anchors))


def grammar(spec: list[dict], n_joints: dict[str, int], horizon: int) -> tuple[str, str]:
    """(regex of a whole plan, regex of one keyframe) for constrained decoding: dt in 1..horizon, one block per part,
    at least one keyframe, so no empty plan and no plan cut off inside a keyframe."""
    num = r"(0|-?[1-9][0-9]{0,3})"
    grip, level = "(open|close)", "(open|close|idle)"
    blocks = []
    for p in spec:
        if p["types"] == ["level"]:
            blocks.append(f"(=|{level})")
        else:
            word = f"( {grip})?" if "grip" in p["types"] else ""
            blocks.append(f"(=|{num}( {num}){{{n_joints[p['name']] - 1}}}{word})")
    init = " ".join(grip if "grip" in p["types"] else level for p in spec if _worded(p))
    dt = "(" + "|".join(str(d) for d in range(horizon, 0, -1)) + ")"
    kf = dt + " \\| " + " \\| ".join(blocks)
    return f"{init}(; {kf})+", kf


def hold_schedule(text: str, prefix_len: int, marks: list, first_step: int, n_steps: int, dt: float) -> list[int]:
    """Real-time execution of a plan generated while the robot runs: the request is sent ``first_step`` control steps
    (``dt`` seconds each) before plan step ``first_step`` is due, and step i can only run once the keyframe covering it
    has streamed out. ``text`` is the full plan (forced start + generated), ``prefix_len`` the forced start's length,
    ``marks`` the server's [[seconds, generated characters so far], ...]. -> hold steps to insert before each of the plan
    steps first_step .. n_steps - 1 (one control step each)."""
    ends, steps, pos = [], 0, 0
    chunks = text.split(";")
    for j, c in enumerate(chunks):
        pos += len(c) + (j < len(chunks) - 1)
        if j == 0:
            continue
        toks = c.split()
        if not toks or not toks[0].lstrip("-").isdigit():
            break
        steps += max(1, int(toks[0]))
        need = pos - prefix_len  # complete once the next ";" (or the end of the text) has streamed
        ready = 0.0 if need <= 0 else next((t for t, n in marks if n >= need), marks[-1][0] if marks else 0.0)
        ends.append((steps, ready))
    done = marks[-1][0] if marks else 0.0
    holds, now = [], first_step * dt
    for i in range(first_step, n_steps):
        ready = next((r for s, r in ends if s >= i + 1), done)
        h = max(0, int(np.ceil((ready - now) / dt - 1e-9)))
        holds.append(h)
        now += (h + 1) * dt
    return holds
