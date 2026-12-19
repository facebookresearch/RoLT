# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM plan server for the RoboTwin 2.0 and GR-1 checkpoints.

Runs in the serving environment; the simulator clients (scripts/eval_robotwin.py, scripts/eval_gr1.py) connect over a
Unix socket. Request: {"image_bytes": [raw RGB bytes], "shapes": [[h, w], ...], "instruction": str, "prefix"?: str};
reply: (text, generated tokens, seconds of the batched call, marks = [[seconds, characters so far], ...] as the text
streamed). Every request queued when a batch starts is generated together; ``--realtime`` generates one request at a time,
so a request's times are its own (batch 1), as for a single robot. Decoding is greedy under the plan grammar (after a
forced start "prefix": whole keyframes only). Engine settings
follow the reported runs per benchmark: RoboTwin with the LM head pruned to the plan alphabet, LLM CUDA graphs up to 2048
tokens and 3 concurrent sequences; GR-1 with vLLM's default LM head and graphs and 32 concurrent sequences. ``--draft`` adds
DFlash speculative decoding (15 tokens per step) with a draft trained for this checkpoint, plus the settings DFlash needs
(FlashAttention 2, or FlashAttention 3 without its ahead-of-time scheduler with ``--fa3_no_aot``; Triton linear-attention
prefill; prefix caching off: FA3's ahead-of-time scheduler breaks DFlash verification and prefix caching with the plan
grammar corrupts some continuations).

  python scripts/serve_robots.py --ckpt <checkpoint> --socket /tmp/rolt.sock [--draft <dflash draft>]
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

# in-process engine: the LM-head patch must apply to the process that runs the model
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402
from rolt.robots import embodiments, plan  # noqa: E402
from rolt.robots.lm_head_prune import install as prune_lm_head  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams  # noqa: E402

STOP_IDS = [248046, 248044]
PLAN_STRINGS = [str(d) for d in range(10)] + ["-", " -", " ", ";", "; ", "|", " |", "=", " =", "open", " open", "close",
                                              " close", "idle", " idle"]  # fmt: skip


def chat_prompt(processor, system_prompt: str, instruction: str, n_images: int) -> str:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": instruction}]},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                                         add_vision_id=True)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--max_batch", type=int, default=None,
                    help="max concurrent sequences (vLLM max_num_seqs); default RoboTwin 3, GR-1 32")
    ap.add_argument("--gpu_mem", type=float, default=0.6, help="vLLM gpu_memory_utilization")
    ap.add_argument("--draft", default=None, help="DFlash draft trained for --ckpt (speculative decoding)")
    ap.add_argument("--realtime", action="store_true", help="one request at a time (batch-1 latency, for real-time evals)")
    ap.add_argument("--prune_lm_head", action="store_true", help="GR-1: logits only for the plan tokens (RoboTwin always)")
    ap.add_argument("--fa3_no_aot", action="store_true",
                    help="with --draft: keep vLLM's default attention (FlashAttention 3 on H100) and turn off its "
                         "ahead-of-time scheduling, which breaks DFlash verification, instead of switching to FA2")
    ap.add_argument("--encoder_graphs", action="store_true",
                    help="CUDA graphs for the vision encoder (faster; vLLM 0.23 has shown rare runaway replies with them)")
    a = ap.parse_args()
    emb = embodiments.from_checkpoint(a.ckpt)
    n_images = len(emb.cameras) * emb.history
    pixels = emb.img_size * emb.img_size
    size = {"shortest_edge": pixels, "longest_edge": pixels}
    processor = AutoProcessor.from_pretrained(a.ckpt, size=size)
    robotwin = emb.name == "robotwin"
    if a.realtime:
        a.max_batch = 1
    elif a.max_batch is None:
        a.max_batch = 3 if robotwin else 32
    allowed, extra = None, {}
    if robotwin or a.prune_lm_head:
        tok = processor.tokenizer
        allowed = sorted({i for s in PLAN_STRINGS for i in tok(s, add_special_tokens=False)["input_ids"]} | set(STOP_IDS))
        prune_lm_head(allowed)
    if robotwin:
        extra["compilation_config"] = {"max_cudagraph_capture_size": 2048}
    if a.encoder_graphs:
        extra["compilation_config"] = {**extra.get("compilation_config", {}), "cudagraph_mm_encoder": True}
    if a.draft:
        extra.update(speculative_config={"method": "dflash", "model": a.draft, "num_speculative_tokens": 15},
                     gdn_prefill_backend="triton")  # fmt: skip
        if a.fa3_no_aot:
            from vllm.v1.attention.backends import flash_attn

            builder_init = flash_attn.FlashAttentionMetadataBuilder.__init__

            def init_no_aot(self, *args, **kwargs):
                builder_init(self, *args, **kwargs)
                self.aot_schedule = False

            flash_attn.FlashAttentionMetadataBuilder.__init__ = init_no_aot
        else:
            extra["attention_config"] = {"flash_attn_version": 2}
    llm = LLM(model=a.ckpt, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": n_images}, mm_processor_kwargs={"size": size}, max_num_seqs=a.max_batch,
              enable_prefix_caching=not a.draft, seed=0, **extra)  # fmt: skip
    whole, kf = plan.grammar(emb.spec, emb.n_joints, emb.horizon)
    params = SamplingParams(temperature=0.0, max_tokens=max(emb.max_new_tokens, 512), stop_token_ids=STOP_IDS,
                            skip_special_tokens=True, seed=0, allowed_token_ids=allowed,
                            structured_outputs=StructuredOutputsParams(regex=whole))  # fmt: skip
    params_cont = params.clone()
    params_cont.structured_outputs = StructuredOutputsParams(regex=f"{kf}(; {kf})*")
    # warm up both grammars before reporting ready (the first request compiles them and the kernels, ~1.5 min)
    blank = [Image.new("RGB", (emb.img_size, emb.img_size)) for _ in range(n_images)]
    warm = {"prompt": chat_prompt(processor, emb.system_prompt, "warm up", n_images),
            "multi_modal_data": {"image": blank if n_images > 1 else blank[0]}}  # fmt: skip
    for p in (params, params_cont):
        llm.generate([warm], p, use_tqdm=False)
    for p in (params, params_cont):
        p.output_kind = RequestOutputKind.DELTA
    engine = llm.llm_engine
    prefetch_params = SamplingParams(temperature=0.0, max_tokens=1)

    requests: queue.Queue = queue.Queue()

    def serve(conn) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            done, slot = threading.Event(), {}
            requests.put((msg, slot, done))
            done.wait()
            conn.send(slot["out"])

    def accept(listener) -> None:
        while True:
            threading.Thread(target=serve, args=(listener.accept(),), daemon=True).start()

    if os.path.exists(a.socket):
        os.remove(a.socket)
    listener = Listener(a.socket, family="AF_UNIX", backlog=128)
    threading.Thread(target=accept, args=(listener,), daemon=True).start()
    Path(a.socket + ".ready").touch()
    print(f"[serve_robots] {a.ckpt} ({emb.name}): {n_images} images, ready on {a.socket}", flush=True)
    while True:
        batch = [requests.get()]
        if batch[0][0].get("op") == "prefetch":  # encode a future history frame now (vLLM keeps it in its encoder cache)
            m, slot, done = batch[0]
            ims = [Image.frombytes("RGB", (w, h), b) for (h, w), b in zip(m["shapes"], m["image_bytes"])]
            llm.generate([{"prompt": chat_prompt(processor, emb.system_prompt, "", len(ims)),
                           "multi_modal_data": {"image": ims if len(ims) > 1 else ims[0]}}], prefetch_params,
                         use_tqdm=False)  # fmt: skip
            slot["out"] = None
            done.set()
            continue
        while len(batch) < a.max_batch:
            try:
                nxt = requests.get_nowait()
            except queue.Empty:
                break
            if nxt[0].get("op") == "prefetch":
                requests.put(nxt)
                break
            batch.append(nxt)
        rids = []
        t0 = time.perf_counter()
        for m, _, _ in batch:
            ims = [Image.frombytes("RGB", (w, h), b) for (h, w), b in zip(m["shapes"], m["image_bytes"])]
            pre = m.get("prefix") or ""
            if pre and not pre.endswith("; "):
                raise ValueError(f"forced start must end with '; ': {pre[-20:]!r}")
            req = {"prompt": chat_prompt(processor, emb.system_prompt, m["instruction"], len(ims)) + pre,
                   "multi_modal_data": {"image": ims if len(ims) > 1 else ims[0]}}  # fmt: skip
            rids.append(str(next(llm.request_counter)))
            engine.add_request(rids[-1], req, params_cont if pre else params)
        texts, ntok, marks = dict.fromkeys(rids, ""), dict.fromkeys(rids, 0), {r: [] for r in rids}
        finish = dict.fromkeys(rids, "")
        while engine.has_unfinished_requests():
            for o in engine.step():
                texts[o.request_id] += o.outputs[0].text
                ntok[o.request_id] += len(o.outputs[0].token_ids)
                marks[o.request_id].append([round(time.perf_counter() - t0, 4), len(texts[o.request_id])])
                if o.finished:
                    finish[o.request_id] = o.outputs[0].finish_reason or ""
        dt = time.perf_counter() - t0
        for (_, slot, done), r in zip(batch, rids):
            if finish[r] == "length":  # a reply that ran to the token limit (runaway plan)
                print(f"[serve_robots] runaway reply ({ntok[r]} tokens): {texts[r][:80]!r}", flush=True)
            slot["out"] = (texts[r], ntok[r], dt, marks[r], finish[r])
            done.set()


if __name__ == "__main__":
    raise SystemExit(main())
