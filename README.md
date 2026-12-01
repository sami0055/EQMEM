# EQ-Mem

**Know When to Look Back: Risk-Controlled Memory Reading for Streaming Video-LLMs**

EQ-Mem reads a frozen video-LLM (stock `transformers` Qwen2.5-VL-7B) through two experts and looks back only when it has to.

| | reads | cost |
|---|---|---|
| perception expert | the last 4 frames at high resolution | about 1k tokens |
| memory expert | 8 temporal groups of the past at low resolution, in their own vision block, then the same window | about 2k tokens |

A question is answered by the perception expert unless that pass is unsure (1 − its top answer probability exceeds a
threshold). The threshold is set by conformal risk control, which bounds the rate at which looking back turns a right
answer into a wrong one by a chosen α. Nothing is trained.

`log.md` says what has been done and where to continue. `experiments.md` has the commands for every experiment of the paper.
`methodology.md` describes the method. `CLAUDE.md` tells a Claude session which experiments to run, in which order.

## Layout

```
configs/            reader configs: eqmem_online.json (OVO-Bench, StreamingBench), eqmem_offline.json, ablations/
splits/             dev.json (the questions every design decision was made on), heldout.json
src/eqmem/
  reader.py         the method: ReaderConfig, GroupStore (causal write), EQReader (deferral read)
  conformal.py      the threshold (conformal risk control) and the confidence score
  stream.py         contexts built from whole temporal groups in one or two vision blocks, with the model's own positions
  clips.py          encodings of a question's clip (stream at low / protocol resolution, recent window), clip cache
  methods.py        what the driver runs: eqmem, recent<n>, fluxmem, full
  trace.py          per-question traces: attention per layer and head, hidden states, first-step logits
  report.py         official metrics, cross-fitted deferral, paired video-cluster statistics
  bench/            OVO-Bench, StreamingBench, Video-MME, MLVU, LongVideoBench: loading, prompts, scoring
  baselines/        FluxMem-fair: a port of the released FluxMem onto the stock model
  hf/               the stock model: handles, multimodal prefill, greedy decoding
scripts/
  run.py                  run methods on a benchmark (multi-GPU, resume-safe, optional traces)
  calibrate.py            set the deferral threshold of a config from stored rows
  report.py               tables and statistics of a run directory
  make_paper_assets.py    paper/results/numbers.tex and the figures
  check_against_pilot.py  compare a new run with the stored pilot rows
  placeholders.py         which placeholders of the paper are still empty, and which experiment fills them
tests/              unit tests on a tiny random Qwen2.5-VL (CPU, a few seconds)
paper/              main.tex (the whole draft in one file), pilot_report.tex; numbers are read from paper/results/numbers.tex
pilot_results/      development-split results (rows with logit-level fields, tables, figures)
```

## Install

```bash
source env.sh                      # paths, thread caps, the virtual environment
pip install -e ".[test]"
python -m pytest -q tests          # 48 passed, 1 skipped (the skipped test needs the FluxMem repository)
```

Tested with Python 3.12, torch 2.14, transformers 4.53.2, on 2 × RTX PRO 6000 (96 GB). One worker needs about 24 GB of GPU
memory at its peak in the online protocol (the FluxMem baseline encodes 256 frames at full resolution).

## Quick start

```bash
# the method and two baselines on OVO-Bench, with traces
python scripts/run.py --bench ovobench --methods eqmem,fluxmem,recent8 --config configs/eqmem_online.json \
    --out $EQMEM_RUNS/main --trace --gpus 0,1 --workers_per_gpu 3

python scripts/report.py --run $EQMEM_RUNS/main --bench ovobench --extra recent8
python scripts/make_paper_assets.py --main $EQMEM_RUNS/main --dev pilot_results/rows --out paper/results
```

In Python:

```python
from eqmem import EQReader, GroupStore, ReaderConfig, fill_store
from eqmem.hf import load_model

runner, processor = load_model()
reader = EQReader(runner, ReaderConfig.from_json("configs/eqmem_online.json"))
store = fill_store(GroupStore(stream.H, stream.W), stream, t_cut=reader.window_start(window))   # causal write
result = reader.answer(prefix_ids, tail_ids, window, store, label_ids=label_ids)                # deferral read
```

`stream` and `window` are `ClipTokens` (`eqmem.clips.QuestionClips` builds them from a video file); `scripts/run.py` is the
complete example.

## What a run stores

For every question and every reader: the answer, its correctness, the log-probability of each answer label at the first
decoding step, confidence features, token counts and timing. For EQ-Mem additionally the deferral score, whether the rule
looked back, and the stream times of the memory groups it read. With `--trace`, one file per question holds the attention of
the last prompt positions per layer and head on every memory group, window group and text segment, head-mean attention
maps over all visual tokens, hidden states of the last prompt position, and the top-50 first-step logits of both passes.
Both experts are always run, so every threshold and every α can be re-scored offline without the GPU.

## Protocol

All readers share the model (bf16, greedy, its own generation settings), the official prompts, 1 fps sampling and the same
decoded frames. Online benchmarks use at most 256 frames at 256 tokens per frame, offline benchmarks at most 1024 frames
at 64 tokens per frame (the settings of FluxMem). The reported EQ-Mem number is cross-fitted: the threshold applied to a
question is calibrated on other videos only (`src/eqmem/report.py`).
