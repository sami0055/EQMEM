"""Run readers on a benchmark. One decode and one encoding per question serve every requested method.

    python scripts/run.py --bench ovobench --methods eqmem,fluxmem,full --config configs/eqmem_online.json \
        --out $EQMEM_RUNS/main --trace --gpus 0,1 --workers_per_gpu 3

Benchmarks   ovobench | streamingbench (online protocol) | videomme | mlvu | longvideobench (offline protocol)
Methods      eqmem (rows <name>, <name>_perception, <name>_memory) | recent<n> | fluxmem | full      (eqmem.methods)

Output, under <out>/<bench>/:
    <row name>/shard_<k>.jsonl     one row per question: answer, correctness, first-token answer-label log-probabilities,
                                   confidence features, token counts, timing (for eqmem also the deferral score, the times
                                   of the memory groups read, and whether the rule deferred)
    <name>/traces/<uid>.pt         with --trace: attention of the last prompt positions per layer and head on every memory
                                   group / window group / text segment, head-mean attention maps over the visual tokens,
                                   hidden states of the last prompt position, top-k first-step logits (eqmem.trace)
    <row name>/rows.jsonl, score.json   written when all shards are done: merged rows and the official score
    errors_<k>.jsonl, run_args.json
The run is resume-safe: a (row name, question) that already has a row is skipped, so the same command continues a run.
A worker that dies (killed, out of memory) is restarted by the parent up to --max_restarts times.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))


def load_questions(args):
    from eqmem import bench
    ids = None
    if args.split:
        ids = json.load(open(args.split)).get(args.bench)
        if ids is None:
            raise KeyError(f"{args.split} has no entry for {args.bench}")
    qs = bench.load(args.bench, args.data_dir, ids=ids, tasks=args.tasks)
    if args.skip_missing:
        qs = [q for q in qs if os.path.exists(q.clip_path)]
    return qs[: args.limit] if args.limit else qs


def _read_keys(path):
    return {json.loads(l)["key"] for l in open(path) if l.strip()} if os.path.exists(path) else set()


def worker(args):
    import torch
    from eqmem import methods as M
    from eqmem.clips import HR_PIXELS, PROTOCOLS, QuestionClips
    from eqmem.hf import configure_processor_pixels, load_model
    from eqmem.bench import protocol_of
    from eqmem.reader import ReaderConfig
    from eqmem.trace import Tracer, trace_path

    k, n = (int(x) for x in args.shard.split("/"))
    names = [m for m in args.methods.split(",") if m]
    runners = {m: M.resolve(m) for m in names}                   # fails early on a typo
    cfg = ReaderConfig.from_json(args.config) if args.config else ReaderConfig()
    if args.lam is not None:
        cfg.lam = float(args.lam)
    questions = load_questions(args)[k::n]
    root = os.path.join(args.out, args.bench)
    paths, done = {}, {}
    for m in names:
        for r in M.row_names(m, args.name):
            paths[r] = os.path.join(root, r, f"shard_{k}.jsonl")
            os.makedirs(os.path.dirname(paths[r]), exist_ok=True)
            done[r] = _read_keys(paths[r])
    trace_dir = os.path.join(root, args.name, "traces")
    torch.manual_seed(1234)
    runner, processor = load_model(args.ckpt, attn=args.attn)
    protocol = PROTOCOLS[args.protocol or protocol_of(args.bench)]
    configure_processor_pixels(processor, protocol.min_pixels, HR_PIXELS)
    env = M.Env(runner=runner, processor=processor, protocol=protocol, cfg=cfg, name=args.name, max_new_tokens=args.max_new_tokens)
    print(f"[shard {k}] {len(questions)} questions | protocol {protocol.name} | methods {names} | reader {cfg.to_dict()}", flush=True)
    files = {r: open(p, "a") for r, p in paths.items()}
    err = open(os.path.join(root, f"errors_{k}.jsonl"), "a")
    t0, n_q = time.time(), 0
    for i, q in enumerate(questions):
        todo = [m for m in names if any(q.uid not in done[r] for r in M.row_names(m, args.name))]
        if not todo:
            continue
        clips = QuestionClips(runner.h, processor, protocol, q.clip_path, q.t_q, q.prompt, cache_dir=args.clip_cache,
                              cache_base_stream=args.cache_base_stream)
        item = M.Item(q=q, clips=clips, label_ids=env.label_ids(q.labels))
        for m in todo:
            try:
                tracer = Tracer(runner.h, token_maps=not args.no_token_maps) if (args.trace and m == "eqmem") else None
                rows = runners[m](env, item, tracer)
                for r, row in rows.items():
                    if q.uid not in done[r]:
                        files[r].write(json.dumps(row) + "\n"); files[r].flush(); done[r].add(q.uid)
                if tracer is not None:
                    main = rows[args.name]
                    tracer.save(trace_path(trace_dir, q.uid), {
                        "key": q.uid, "bench": q.bench, "video_id": q.video_id, "task": q.task, "group": q.group, "gold": q.gold,
                        "labels": q.labels, "t_q": q.t_q, "prompt": q.prompt, "config": cfg.to_dict(), "protocol": protocol.name,
                        "defer_score": main.get("defer_score"), "mem_times": main.get("mem_times"), "window_times": main.get("window_times"),
                        "correct": {r: rows[r].get("correct") for r in rows}})
            except Exception as ex:                               # keep the shard alive
                err.write(json.dumps({"key": q.uid, "method": m, "error": repr(ex)[:400], "trace": traceback.format_exc()[-2000:]}) + "\n"); err.flush()
                print(f"[shard {k}] error on {q.uid} / {m}: {repr(ex)[:300]}", flush=True)
                torch.cuda.empty_cache()
        clips.release()
        n_q += 1
        if n_q % 10 == 0:
            rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
            print(f"[shard {k}] {i + 1}/{len(questions)} questions, {(time.time() - t0) / n_q:.1f} s/question, "
                  f"host memory {rss:.1f} GB, GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print(f"[shard {k}] finished {n_q} questions in {(time.time() - t0) / 60:.1f} min", flush=True)


def collect(args) -> dict:
    """Merge the shards of every row file and write the official score next to them."""
    from eqmem import bench
    out = {}
    root = os.path.join(args.out, args.bench)
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        rows = {}
        for f in sorted(glob.glob(os.path.join(d, "shard_*.jsonl"))):
            for l in open(f):
                if l.strip():
                    r = json.loads(l)
                    rows[r["key"]] = r
        if not rows:
            continue
        rows = list(rows.values())
        with open(os.path.join(d, "rows.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        score = bench.aggregate(args.bench, [r for r in rows if r.get("correct") is not None])
        score["n_rows"] = len(rows)
        score["mean_tokens"] = sum(r.get("n_prefilled", r.get("n_kept", 0)) for r in rows) / len(rows)
        json.dump(score, open(os.path.join(d, "score.json"), "w"), indent=1)
        out[os.path.basename(d)] = score
    return out


def parent(args):
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    slots = [g for g in gpus for _ in range(args.workers_per_gpu)]
    root = os.path.join(args.out, args.bench)
    os.makedirs(root, exist_ok=True)
    json.dump({**vars(args), "argv": sys.argv, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(root, f"run_args_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w"), indent=1)

    def start(i):
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--shard", f"{i}/{len(slots)}"],
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=slots[i]))
    procs = {i: start(i) for i in range(len(slots))}
    restarts, codes = {i: 0 for i in procs}, {}
    while procs:                                                  # a worker that dies is restarted: finished questions are skipped
        time.sleep(5)
        for i, p in list(procs.items()):
            code = p.poll()
            if code is None:
                continue
            del procs[i]
            if code != 0 and restarts[i] < args.max_restarts:
                restarts[i] += 1
                print(f"[parent] worker {i} exited with code {code}; restart {restarts[i]}/{args.max_restarts}", flush=True)
                procs[i] = start(i)
            else:
                codes[i] = code
    codes = [codes[i] for i in sorted(codes)]
    print("worker exit codes", codes, "restarts", [restarts[i] for i in sorted(restarts)], flush=True)
    for name, score in collect(args).items():
        print(f"{name:28s} {json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in score.items() if k not in ('tasks', 'note')})}")
    n_err = sum(sum(1 for l in open(f) if l.strip()) for f in glob.glob(os.path.join(root, "errors_*.jsonl")))
    print(f"errors logged so far: {n_err} (see {root}/errors_*.jsonl)")
    sys.exit(0 if not any(codes) else 1)


def main():
    from eqmem.bench import NAMES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True, choices=NAMES)
    p.add_argument("--methods", default="eqmem", help="comma-separated: eqmem, recent<n>, fluxmem, full")
    p.add_argument("--config", default=None, help="reader config (configs/eqmem_online.json, configs/eqmem_offline.json)")
    p.add_argument("--lam", type=float, default=None, help="override the deferral threshold of the config")
    p.add_argument("--name", default="eqmem", help="prefix of the eqmem row files (use another name for an ablation config)")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--data_dir", default=os.environ.get("EQMEM_DATA", "data"))
    p.add_argument("--split", default=None, help="JSON {bench: [question ids]} restricting the run (splits/*.json)")
    p.add_argument("--tasks", nargs="+", default=None, help="OVO-Bench: task names or realtime / backward / forward / mc; MLVU: task names")
    p.add_argument("--limit", type=int, default=None); p.add_argument("--skip_missing", action="store_true")
    p.add_argument("--protocol", default=None, choices=["online", "offline"], help="default: by benchmark")
    p.add_argument("--trace", action="store_true", help="save attention / hidden-state / logit traces of the eqmem passes")
    p.add_argument("--no_token_maps", action="store_true", help="traces without the per-token attention maps (smaller files)")
    p.add_argument("--clip_cache", default=os.environ.get("EQMEM_CLIP_CACHE"), help="directory for encoded clips (optional)")
    p.add_argument("--cache_base_stream", action="store_true", help="also cache the full-resolution stream (0.45 GB per question online)")
    p.add_argument("--ckpt", default="Qwen/Qwen2.5-VL-7B-Instruct"); p.add_argument("--attn", default="sdpa")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--gpus", default="0"); p.add_argument("--workers_per_gpu", type=int, default=1)
    p.add_argument("--max_restarts", type=int, default=5, help="times a worker that died is restarted (its finished questions are kept)")
    p.add_argument("--shard", default=None, help=argparse.SUPPRESS); p.add_argument("--collect", action="store_true", help="only merge shards and score")
    args = p.parse_args()
    if args.collect:
        for name, score in collect(args).items():
            print(name, json.dumps(score))
        return
    if args.shard:
        return worker(args)
    parent(args)


if __name__ == "__main__":
    main()
