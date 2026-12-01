"""The readers the driver runs on a question. Each returns {row name: row fields}; one decode and one encoding of the clip
serve all of them.

    eqmem        the method: perception pass, deferral score, memory pass. Rows `<name>` (the answer the deferral rule
                 gives with the config's threshold), `<name>_perception` and `<name>_memory` (each expert alone, always
                 run, so that every threshold can be re-scored offline by scripts/report.py)
    recent<n>    the last n frames at the window resolution: the recent-only reader (SimpleStream); recent4 at the
                 config's window resolution is identical to `<name>_perception`
    fluxmem      FluxMem-fair: our port of the released FluxMem on the stock model, no query-anchored window
    full         the unmodified model on the whole clip at the protocol's resolution (the "Qwen2.5-VL" baseline row)

Every row carries the first-token answer-label log-probabilities, the confidence features, token counts and timing.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from . import bench
from .bench.logits import candidate_ids, first_token_report
from .clips import WINDOW_PIXELS, Protocol, QuestionClips
from .conformal import confidence_features
from .hf import Runner
from .reader import EQReader, GroupStore, ReaderConfig, fill_store
from .stream import compose, cue_ids
from .trace import Tracer, logits_summary


@dataclass
class Env:
    runner: Runner
    processor: object
    protocol: Protocol
    cfg: ReaderConfig
    name: str = "eqmem"
    max_new_tokens: int = 128
    cache: Dict[str, object] = field(default_factory=dict)

    @property
    def h(self):
        return self.runner.h

    def reader(self) -> EQReader:
        if "reader" not in self.cache:
            cues = cue_ids(self.processor.tokenizer) if self.cfg.cues else None
            self.cfg.max_new_tokens = int(self.max_new_tokens)
            self.cache["reader"] = EQReader(self.runner, self.cfg, cue_ids=cues)
        return self.cache["reader"]

    def label_ids(self, labels: Optional[List[str]]):
        if not labels:
            return None
        key = ("labels", tuple(labels))
        if key not in self.cache:
            self.cache[key] = candidate_ids(self.processor.tokenizer, labels)
        return self.cache[key]

    def decode(self, tokens) -> str:
        return self.processor.batch_decode([list(tokens)], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


@dataclass
class Item:
    q: bench.Question
    clips: QuestionClips
    label_ids: Optional[dict]


def make_row(env: Env, item: Item, gen, extra: Optional[dict] = None) -> dict:
    """The stored row of one generation: the benchmark's fields and `correct`, plus the logit-level fields."""
    response = env.decode(gen.tokens)
    row = item.q.base_row(response)
    row.update({"n_input": int(gen.n_input), "n_kept": int(gen.n_kept)})
    if gen.first_logits is not None:
        if item.label_ids:
            row.update(first_token_report(gen.first_logits, item.label_ids, item.q.gold))
        row["conf"] = [round(float(x), 5) for x in confidence_features(gen.first_logits, item.label_ids).tolist()]
    row.update(extra or {})
    return bench.finish_row(item.q, response, row)


# ------------------------------------------------------------------------------------------ EQ-Mem
def run_eqmem(env: Env, item: Item, tracer: Optional[Tracer] = None) -> Dict[str, dict]:
    cfg, reader, proto = env.cfg, env.reader(), env.protocol
    wpix = WINDOW_PIXELS[cfg.window_res]
    window = item.clips.clip("recent", wpix)
    stream = item.clips.clip("stream", proto.memory_pixels)
    prefix, tail = item.clips.prompt_parts("recent", wpix)
    # write: causal replay of the stream into the store (no question is involved)
    store = GroupStore(stream.H, stream.W, cfg.store_groups, cfg.store_policy)
    fill_store(store, stream, t_cut=reader.window_start(window))
    # read
    reader.observer = tracer.observer if tracer is not None else None
    t0 = time.time()
    res = reader.answer(prefix, tail, window, store, label_ids=item.label_ids, run_both=True)
    seconds = time.time() - t0
    reader.observer = None
    groups = res.info["groups"]
    win_groups = reader.window_groups(window)
    common = {"defer_score": round(res.score, 6), "n_stored": res.info["n_stored"], "n_mem_groups": len(groups),
              "mem_times": [round(store.t_first[g], 2) for g in groups] if len(groups) <= 128 else None,
              "window_times": [round(float(window.times[g]), 2) for g in win_groups]}
    rows = {
        f"{env.name}_perception": make_row(env, item, res.perception, {**common, "method": f"{env.name}_perception"}),
        f"{env.name}_memory": make_row(env, item, res.memory, {**common, "method": f"{env.name}_memory"}),
        env.name: make_row(env, item, res.memory if res.deferred else res.perception,
                           {**common, "method": env.name, "deferred": bool(res.deferred), "defer_lambda": res.lam,
                            "n_prefilled": int(res.n_prefilled), "seconds": round(seconds, 3)}),
    }
    if tracer is not None:
        tracer.add("perception", **logits_summary(res.perception.first_logits, item.label_ids), tokens=list(res.perception.tokens))
        tracer.add("memory", **logits_summary(res.memory.first_logits, item.label_ids), tokens=list(res.memory.tokens),
                   mem_times=[float(store.t_first[g]) for g in groups], mem_index=[int(store.index[g]) for g in groups])
    return rows


# ------------------------------------------------------------------------------------------ baselines
def run_recent(n_frames: int, res: str = "") -> Callable:
    def run(env: Env, item: Item, tracer: Optional[Tracer] = None) -> Dict[str, dict]:
        r = res or env.cfg.window_res
        window = item.clips.clip("recent", WINDOW_PIXELS[r])
        prefix, tail = item.clips.prompt_parts("recent", WINDOW_PIXELS[r])
        n = max(1, int(n_frames) // int(env.h.temporal_patch_size))
        groups = list(range(max(0, window.T - n), window.T))
        ctx = compose(env.h, prefix, tail, [[(window, groups)]])
        t0 = time.time()
        gen = env.runner.generate_state(env.runner.state_from_context(ctx), max_new_tokens=env.max_new_tokens)
        name = f"recent{n_frames}{res}"
        return {name: make_row(env, item, gen, {"method": name, "seconds": round(time.time() - t0, 3), "n_visual": int(ctx.n_visual)})}
    return run


def run_fluxmem(env: Env, item: Item, tracer: Optional[Tracer] = None) -> Dict[str, dict]:
    from .baselines import FluxMemPolicy
    h, proto = env.h, env.protocol
    if "flux" not in env.cache:
        pol = FluxMemPolicy(h.vision_start_token_id, h.vision_end_token_id, short_frames=proto.flux_short, medium_frames=proto.flux_medium,
                            temporal_patch_size=h.temporal_patch_size)
        env.cache["flux"] = (Runner(env.runner.model, pol, h), pol)
    runner, pol = env.cache["flux"]
    pol.current_key = item.q.uid
    batch, _ = item.clips.batch("stream", proto.base_pixels)
    t0 = time.time()
    gen = runner.generate(batch, max_new_tokens=env.max_new_tokens, use_memory=True)
    return {"fluxmem": make_row(env, item, gen, {"method": "fluxmem", "seconds": round(time.time() - t0, 3),
                                                 "n_visual": int(gen.stats.get("n_kept_visual", 0) or 0)})}


def run_full(env: Env, item: Item, tracer: Optional[Tracer] = None) -> Dict[str, dict]:
    batch, _ = item.clips.batch("stream", env.protocol.base_pixels)
    t0 = time.time()
    gen = env.runner.generate(batch, max_new_tokens=env.max_new_tokens, use_memory=False)
    n_vis = int(item.clips.clip("stream", env.protocol.base_pixels).feats.shape[0])
    return {"full": make_row(env, item, gen, {"method": "full", "seconds": round(time.time() - t0, 3), "n_visual": n_vis})}


# ------------------------------------------------------------------------------------------ registry
def resolve(method: str) -> Callable:
    if method == "eqmem":
        return run_eqmem
    if method == "fluxmem":
        return run_fluxmem
    if method == "full":
        return run_full
    m = re.match(r"^recent(\d+)([hmx]?)$", method)
    if m:
        return run_recent(int(m.group(1)), m.group(2))
    raise KeyError(f"unknown method {method!r}: use eqmem, recent<n>, fluxmem or full")


def row_names(method: str, name: str = "eqmem") -> List[str]:
    """The row files a method writes."""
    return [name, f"{name}_perception", f"{name}_memory"] if method == "eqmem" else [method]
