# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the GR-1 training pack from the GR-1 tabletop LeRobot datasets (GR00T simulation release, as used by StarVLA).

    python scripts/prepare_gr1.py --src data/gr1 --out data/gr1_pack [--joints_out data/gr1_joints_pack]

--src holds the 24 LeRobot datasets <src>/gr1_unified.<task>/{data,meta,videos}. Videos stay in --src.

  --out         training pack (family gr1_abs): L / R_joints (N, 7), W_joints (N, 3) = commanded joints (action column,
                rad); LH / RH_level (N,) = index of the nearest hand command level (open, close, idle);
                state_<L|R|W|LH|RH>.npy = measured joints (observation.state, rad), frame-aligned with the commands
  --joints_out  optional, not used for training (family gr1_joints): L / R / W_joints as above, LH / RH_joints (N, 6) =
                deg2rad(10 x hand command units)

Both have meta.json (family, datasets [{name, root (relative to --src), chunks_size}], cameras, fps, spec, tasks,
frames, episodes; pack_gr1_abs adds state_parts, source_pack, levels, check) and episodes.npz (offset, length, ds_id,
ep_index, task_id); all arrays float32, episodes concatenated in dataset then episode order.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

CAMERAS = ["observation.images.ego_view"]
# gr1_unified 44-D state / action layout (meta/modality.json)
SL = {
    "L_arm": slice(0, 7),
    "L_hand": slice(7, 13),
    "R_arm": slice(22, 29),
    "R_hand": slice(29, 35),
    "W": slice(41, 44),
}
JOINTS_SPEC = [{"name": n, "types": ["joints"]} for n in ("L", "LH", "R", "RH", "W")]
ABS_SPEC = [
    {"name": "L", "types": ["joints"]},
    {"name": "R", "types": ["joints"]},
    {"name": "W", "types": ["joints"]},
    {"name": "LH", "types": ["level"]},
    {"name": "RH", "types": ["level"]},
]
STATE_PARTS = [("L", "L_arm"), ("R", "R_arm"), ("W", "W"), ("LH", "L_hand"), ("RH", "R_hand")]
# hand command levels in controller units, in plan-level order (open, close, idle)
HAND_LEVELS = np.array([[-1.5, -1.5, -1.5, -1.5, -3.0, 3.0], [1.5, 1.5, 1.5, 1.5, 3.0, 3.0], [0.0] * 6])


def read_episodes(root, columns, threads):
    """[(episode_index, DataFrame)] of a LeRobot v2 dataset; parquet reads overlapped (network filesystems are
    latency-bound)."""
    paths = sorted(glob.glob(f"{root}/data/chunk-*/episode_*.parquet"))
    with ThreadPoolExecutor(threads) as pool:
        dfs = pool.map(lambda p: pd.read_parquet(p, columns=columns), paths)
        return [(int(os.path.basename(p)[8:-8]), df) for p, df in zip(paths, dfs)]


def tasks_of(root):
    with open(f"{root}/meta/tasks.jsonl") as f:
        return {int(r["task_index"]): r["task"] for r in map(json.loads, f)}


def column(df, key):
    # float32 first: the reference packs were built from float32 column dumps of the float64 parquet values
    return np.stack(df[key].to_numpy()).astype(np.float32)


def joints_signals(act):
    a = act.astype(np.float64)
    hand = lambda x: np.deg2rad(10.0 * x)  # noqa: E731  plans write joints in degrees: 10 x hand command units
    return {
        "L_joints": a[:, SL["L_arm"]], "LH_joints": hand(a[:, SL["L_hand"]]),
        "R_joints": a[:, SL["R_arm"]], "RH_joints": hand(a[:, SL["R_hand"]]),
        "W_joints": a[:, SL["W"]],
    }  # fmt: skip


def save_pack(out, cols, rows, meta):
    os.makedirs(out, exist_ok=True)
    for k, v in cols.items():
        np.save(f"{out}/{k}.npy", np.concatenate(v))
    np.savez(f"{out}/episodes.npz", **{k: np.asarray(v, dtype=np.int64) for k, v in rows.items()})
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{out}: {len(meta['datasets'])} datasets, {meta['episodes']} episodes, {meta['frames']} frames")


def main():  # noqa: C901
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="GR-1 LeRobot root (contains gr1_unified.*)")
    ap.add_argument("--out", required=True, help="output training pack directory (gr1_abs)")
    ap.add_argument("--joints_out", help="optional output directory for the gr1_joints pack")
    ap.add_argument("--threads", type=int, default=64)
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    roots = [r for r in glob.glob(f"{src}/gr1_unified.*") if os.path.isdir(f"{r}/data")]
    rel = {r: os.path.relpath(r, src) for r in roots}
    name = {r: "GR1__" + rel[r] for r in roots}
    roots.sort(key=lambda r: f"{name[r]}__000.npz")

    datasets, tasks, task_id = [], [], {}
    rows = {k: [] for k in ("offset", "length", "ds_id", "ep_index", "task_id")}
    cmd = {f"{n}_joints": [] for n in ("L", "LH", "R", "RH", "W")}
    state = {f"state_{n}": [] for n, _ in STATE_PARTS}
    level = {f"{h}_level": [] for h in ("LH", "RH")}
    act_err, level_dev, total = 0.0, 0.0, 0
    for ds, root in enumerate(roots):
        with open(f"{root}/meta/info.json") as f:
            info = json.load(f)
        datasets.append({"name": name[root], "root": rel[root], "chunks_size": int(info.get("chunks_size", 1000))})
        texts = tasks_of(root)
        for ep, df in read_episodes(root, ["observation.state", "action", "task_index"], args.threads):
            act, st = column(df, "action"), column(df, "observation.state")
            t = texts.get(int(df["task_index"].iloc[0]), "")
            task_id.setdefault(t, len(tasks))
            if task_id[t] == len(tasks):
                tasks.append(t)
            T = len(act)
            for k, v in (("offset", total), ("length", T), ("ds_id", ds), ("ep_index", ep), ("task_id", task_id[t])):
                rows[k].append(v)
            sig = {k: v.astype(np.float32) for k, v in joints_signals(act).items()}
            for k, v in sig.items():
                cmd[k].append(v)
            for n, k in STATE_PARTS:
                state[f"state_{n}"].append(st[:, SL[k]])
            for n, k in (("L", "L_arm"), ("R", "R_arm"), ("W", "W")):
                act_err = max(act_err, float(np.abs(act[:, SL[k]] - sig[f"{n}_joints"]).max()))
            for h, k in (("LH", "L_hand"), ("RH", "R_hand")):
                act_err = max(act_err, float(np.abs(np.deg2rad(10 * act[:, SL[k]]) - sig[f"{h}_joints"]).max()))
                dist = np.abs(act[:, None, SL[k]].astype(np.float64) - HAND_LEVELS[None]).sum(2)
                level[f"{h}_level"].append(dist.argmin(1).astype(np.float32))
                level_dev = max(level_dev, float(dist.min(1).max()))
            total += T
        print(f"{name[root]}: done (max |action - pack| {act_err:.2e}, max hand-level deviation {level_dev:.2e})",
              flush=True)  # fmt: skip

    meta = {
        "family": "gr1_joints",
        "datasets": datasets,
        "cameras": CAMERAS,
        "fps": 20,
        "spec": JOINTS_SPEC,
        "tasks": tasks,
        "frames": total,
        "episodes": len(rows["length"]),
    }
    if args.joints_out:
        save_pack(args.joints_out, cmd, rows, meta)
    meta.update(family="gr1_abs", spec=ABS_SPEC, state_parts=[n for n, _ in STATE_PARTS], source_pack="pack_gr1_joints",
                levels=["open", "close", "idle"],
                check={"max_abs_action_minus_pack": act_err, "max_hand_level_deviation": level_dev})  # fmt: skip
    abs_cols = {k: cmd[k] for k in ("L_joints", "R_joints", "W_joints")} | level | state
    save_pack(args.out, abs_cols, rows, meta)


if __name__ == "__main__":
    main()
