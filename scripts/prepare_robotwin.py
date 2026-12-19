# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the RoboTwin 2.0 training pack (joint space) from the StarVLA RoboTwin LeRobot release.

    python scripts/prepare_robotwin.py --src data/robotwin --out data/robotwin_pack

--src holds the LeRobot datasets as <src>/{Clean,Randomized}/<task>/{data,meta,videos}. Output (read by the training
dataset; videos stay in --src):

    meta.json      family, datasets [{name, root (relative to --src), chunks_size}], cameras, fps, spec, tasks, frames,
                   episodes
    episodes.npz   offset, length, ds_id, ep_index, task_id (int64, one row per episode)
    L_joints.npy, R_joints.npy (N, 6) rad; L_grip.npy, R_grip.npy (N,) +1 closed / -1 open; float32, all episodes
                   concatenated in dataset then episode order

The recorded joint angles are the targets RoboTwin's take_action executes (state == previous command), so joint-space
targets need no IK at execution.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

CAMERAS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]
SPEC = [
    {"name": "L", "types": ["joints", "grip"]},
    {"name": "R", "types": ["joints", "grip"]},
]
FIELDS = ["L_grip", "L_joints", "R_grip", "R_joints"]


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


def episode_signals(df):
    s = np.stack(df["observation.state"].to_numpy())
    # RoboTwin gripper state: 1 = open, 0 = closed (continuous); binarized at the midpoint
    return {
        "L_joints": s[:, 0:6].astype(np.float64),
        "R_joints": s[:, 7:13].astype(np.float64),
        "L_grip": np.where(s[:, 6] < 0.5, 1.0, -1.0),
        "R_grip": np.where(s[:, 13] < 0.5, 1.0, -1.0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="RoboTwin LeRobot root (contains Clean/ and Randomized/)")
    ap.add_argument("--out", required=True, help="output pack directory")
    ap.add_argument("--threads", type=int, default=64)
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    roots = [r for r in glob.glob(f"{src}/*/*") if os.path.isdir(f"{r}/data")]
    rel = {r: os.path.relpath(r, src) for r in roots}
    name = {r: "ROBOTWIN__" + rel[r].replace("/", "__") for r in roots}
    # dataset order of the reference pack: sorted per-dataset shard file names "<name>__000.npz"
    roots.sort(key=lambda r: f"{name[r]}__000.npz")

    datasets, tasks, task_id = [], [], {}
    rows = {k: [] for k in ("offset", "length", "ds_id", "ep_index", "task_id")}
    cols = {k: [] for k in FIELDS}
    total = 0
    for ds, root in enumerate(roots):
        with open(f"{root}/meta/info.json") as f:
            info = json.load(f)
        datasets.append({"name": name[root], "root": rel[root], "chunks_size": int(info.get("chunks_size", 1000))})
        texts = tasks_of(root)
        frames = 0
        for ep, df in read_episodes(root, ["observation.state", "task_index"], args.threads):
            sig = episode_signals(df)
            t = texts.get(int(df["task_index"].iloc[0]), "")
            task_id.setdefault(t, len(tasks))
            if task_id[t] == len(tasks):
                tasks.append(t)
            T = len(sig["L_grip"])
            for k, v in (("offset", total), ("length", T), ("ds_id", ds), ("ep_index", ep), ("task_id", task_id[t])):
                rows[k].append(v)
            for k in FIELDS:
                cols[k].append(sig[k].astype(np.float32))
            total += T
            frames += T
        print(f"{name[root]}: {frames} frames", flush=True)

    os.makedirs(args.out, exist_ok=True)
    for k, v in cols.items():
        np.save(f"{args.out}/{k}.npy", np.concatenate(v))
    np.savez(f"{args.out}/episodes.npz", **{k: np.asarray(v, dtype=np.int64) for k, v in rows.items()})
    meta = {
        "family": "robotwin_joints",
        "datasets": datasets,
        "cameras": CAMERAS,
        "fps": 15,
        "spec": SPEC,
        "tasks": tasks,
        "frames": total,
        "episodes": len(rows["length"]),
    }
    with open(f"{args.out}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.out}: {len(datasets)} datasets, {meta['episodes']} episodes, {total} frames, {len(tasks)} tasks")


if __name__ == "__main__":
    main()
