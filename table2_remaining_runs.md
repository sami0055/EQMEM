# Table 2: remaining runs

These are the runs still needed to fill Table 2 (`tab:overall`, "Online and offline benchmarks") of the paper. Every
command below is meant to be run on a Linux GPU machine from the repository root. Nothing here edits the paper: send the
output folders back (Section 5) and the paper numbers are regenerated from them.


| Table 2 row | Row file(s) | Produced by `--methods` |
|---|---|---|
| Qwen2.5-VL, full prefix | `full` | `full` |
| Last 4 frames (recent only) | `eqmem_perception` | `eqmem` |
| FluxMem-fair (our port) | `fluxmem` | `fluxmem` |
| EQ-Mem, memory expert alone | `eqmem_memory` | `eqmem` |
| EQ-Mem | `eqmem` | `eqmem` |

State of the cells:

| Column | full prefix | last 4 frames | FluxMem-fair | memory expert | EQ-Mem |
|---|---|---|---|---|---|
| StreamingBench real-time | done | done | done | done | done |
| OVO-Bench overall | **Run A** | done | **Run A** | done | done |
| Tok. (k), measured on OVO-Bench | **Run A** | done | **Run A** | done | done |
| Video-MME short / medium / long / all | **Run B** | **Run B** | **Run B** | **Run B** | **Run B** |
| MLVU M-Avg | **Run B** | **Run B** | **Run B** | **Run B** | **Run B** |
| LongVideoBench val | **Run B** | **Run B** | **Run B** | **Run B** | **Run B** |

- **Run A:** OVO-Bench backward and forward tasks (2,198 questions) for `full` and `fluxmem`. Their real-time tasks
  (837 questions) are already done. The overall score and Tok. need all three task groups.
- **Run B:** the offline benchmarks (Video-MME, MLVU, LongVideoBench) for all methods. These were never run.

## 1. Setup (once per machine)

`env.sh` assumes the repository is at `/workspace/EQMem_final`, data in `/workspace/eqmem_data`, runs in
`/workspace/eqmem_runs` and a virtualenv at `/venv/main`. If your paths differ, edit the `export` lines of `env.sh` first.

```bash
source /workspace/EQMem_final/env.sh          # run this in every new shell

pip install -e ".[test]" "transformers==4.53.2" hf_transfer
hf download Qwen/Qwen2.5-VL-7B-Instruct      # about 16 GB, into $HF_HOME
python -m pytest -q tests                     # expect: 48 passed, 1 skipped

# record the software versions (send this file back with the results)
mkdir -p $EQMEM_RUNS/logs
{ nvidia-smi; python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"; pip freeze; } \
    > $EQMEM_RUNS/logs/machine_info.txt
```

**GPU memory:** a `full` (full-prefix) worker needs about 30 to 35 GB of GPU memory. The commands below use
`--workers_per_gpu 2`, which is right for 80 to 96 GB GPUs. **On 40 to 48 GB GPUs use `--workers_per_gpu 1`.**
Set the GPU list once:

```bash
export GPUS=0,1          # e.g. 0 for one GPU, 0,1,2,3 for four
export WPG=2             # workers per GPU (1 on GPUs with less than 80 GB)
```

**Rules for every run**

- Each run is **resume-safe**: if it stops (crash, reboot, time limit), run the exact same command again and finished
  questions are skipped.
- **Do not change `--gpus` or `--workers_per_gpu` when you resume a run.** Worker k only reads its own `shard_k.jsonl`,
  so changing the worker count makes the run redo most finished questions.
- Run one job at a time: each job uses all the GPUs in `$GPUS`.
- A run is finished when its log ends with `worker exit codes [0, 0, ...]` followed by the score lines. Errors on single
  questions go to `<out>/<bench>/errors_*.jsonl` and do not stop the run. Running the command again retries them.
- To stop a run, kill the `run.py` parent and then its workers by PID (`ps aux | grep "[s]cripts/run.py"`). Do **not** use
  `pkill -f "scripts/run.py"`, because it also kills the shell that types it.

## 2. Data

### 2a. OVO-Bench (Run A; 143 GB unpacked)

```bash
cd $EQMEM_DATA
mkdir -p OVO-Bench/data
curl -sL -o OVO-Bench/data/ovo_bench_new.json https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/main/data/ovo_bench_new.json
hf download JoeLeelyf/OVO-Bench --repo-type dataset --include "chunked_videos.tar.part*" --local-dir OVO-Bench/data
(cd OVO-Bench/data && cat chunked_videos.tar.part* | tar -x && rm chunked_videos.tar.part*)
cd $EQMEM_ROOT
```

### 2b. Offline benchmarks (Run B)

MLVU and LongVideoBench are **gated**. Open both dataset pages on huggingface.co while logged in, accept the terms,
then run `hf auth login`. Sizes: Video-MME about 101 GB, MLVU about 430 GB, LongVideoBench about 162 GB, plus room to
unpack. If the disk cannot hold all three, download, run and delete them **one at a time**.

```bash
cd $EQMEM_DATA
# Video-MME (public)
hf download lmms-lab/Video-MME --repo-type dataset --local-dir Video-MME --include "videomme/*" "videos_chunked_*.zip"
(cd Video-MME && for z in videos_chunked_*.zip; do unzip -q -o "$z" && rm "$z"; done)
ls Video-MME/data | wc -l                       # expect 900

# MLVU (gated; the seven multiple-choice tasks only)
hf download MLVU/MVLU --repo-type dataset --local-dir MLVU \
    --include "MLVU/json/[1-7]_*.json" "MLVU/video/[1-7]_*/*"

# LongVideoBench (gated)
hf download longvideobench/LongVideoBench --repo-type dataset --local-dir LongVideoBench --include "lvb_val.json" "videos.tar.part.*"
(cd LongVideoBench && cat videos.tar.part.* | tar -x && rm videos.tar.part.*)
cd $EQMEM_ROOT
```

### 2c. Check the data

```bash
python - <<'EOF'
import os, sys; sys.path.insert(0, "src")
from eqmem import bench
for b in bench.NAMES:
    try:
        qs = bench.load(b, os.environ["EQMEM_DATA"])
        print(f"{b:16s} {len(qs):5d} questions, {sum(not os.path.exists(q.clip_path) for q in qs)} missing videos")
    except Exception as e:
        print(f"{b:16s} not available ({type(e).__name__})")
EOF
```

Expected: ovobench 3035, videomme 2700, mlvu 2174, longvideobench 1337, each with 0 missing videos. StreamingBench is
not needed and may show "not available".

## 3. Run A: OVO-Bench backward and forward, full prefix and FluxMem-fair

This is one launch for both methods, so each video is decoded only once. There are 2,198 questions.

```bash
source /workspace/EQMem_final/env.sh
nohup python scripts/run.py --bench ovobench --methods fluxmem,full --tasks backward forward \
    --out $EQMEM_RUNS/table2_ovo --gpus $GPUS --workers_per_gpu $WPG \
    > $EQMEM_RUNS/logs/table2_ovo_bwfw.log 2>&1 &
```

Follow progress with:

```bash
tail -n 5 $EQMEM_RUNS/logs/table2_ovo_bwfw.log
cat $EQMEM_RUNS/table2_ovo/ovobench/full/shard_*.jsonl    | wc -l     # 2198 when done
cat $EQMEM_RUNS/table2_ovo/ovobench/fluxmem/shard_*.jsonl | wc -l     # 2198 when done
```

**Time estimate:** earlier runs measured about 28 s per question per worker for `full` and 29 s for `fluxmem`. On
2 × 96 GB GPUs with 4 workers, expect about 7 to 8 hours. This is an estimate: the combined launch was not timed.

**When it finishes,** run the same command once more. It should do nothing, or only retry the questions listed in
`errors_*.jsonl`.

## 4. Run B: offline benchmarks (Video-MME, MLVU, LongVideoBench)

Do the benchmarks one at a time, in this order: `videomme`, `mlvu`, `longvideobench`. Each benchmark has two steps:

1. Choose EQ-Mem's read size on a small development subset (about 300 questions).
2. Run the full benchmark with that read size.

### Step 1: choose the read size

```bash
source /workspace/EQMem_final/env.sh
B=videomme                                    # then mlvu, then longvideobench

# 1a. development subset: whole videos, shuffled with seed 0, until about 300 questions (adds $B to splits/offline_dev.json)
python - <<EOF
import json, os, random, sys; sys.path.insert(0, "src")
from eqmem import bench
qs = bench.load("$B", os.environ["EQMEM_DATA"])
vids = sorted({q.video_id for q in qs}); random.Random(0).shuffle(vids)
keep, n = set(), 0
for v in vids:
    if n >= 300: break
    keep.add(v); n += sum(q.video_id == v for q in qs)
p = "splits/offline_dev.json"; d = json.load(open(p)) if os.path.exists(p) else {}
d["$B"] = [q.uid for q in qs if q.video_id in keep]
json.dump(d, open(p, "w")); print("$B", len(d["$B"]), "development questions from", len(keep), "videos")
EOF

# 1b. three read sizes (32 groups, 128 groups, all groups)
for K in k32 k128 kall; do
  python scripts/run.py --bench $B --methods eqmem --config configs/ablations/offline_$K.json --name eqmem_$K \
      --split splits/offline_dev.json --out $EQMEM_RUNS/offline_dev --gpus $GPUS --workers_per_gpu $WPG \
      >> $EQMEM_RUNS/logs/offline_dev_$B.log 2>&1
done

# 1c. one report per read size (saved, so the choice can be checked later)
for K in k32 k128 kall; do
  python scripts/report.py --run $EQMEM_RUNS/offline_dev --bench $B --name eqmem_$K \
      | tee $EQMEM_RUNS/logs/offline_dev_${B}_$K.txt
done
```

**Choose K:** use the three reports and take the K whose **EQ** row has the highest accuracy. If two are within
0.5 points, use the **M** row to decide. If they are still level, take the smaller K because it uses fewer tokens.
Write the choice down, for example in `$EQMEM_RUNS/logs/offline_choice.txt`:

```bash
echo "$B K=k128" >> $EQMEM_RUNS/logs/offline_choice.txt     # example: write the K you chose
```

### Step 2: the full benchmark with the chosen read size

```bash
source /workspace/EQMem_final/env.sh
B=videomme                                    # the same benchmark as Step 1
K=k128                                        # the K chosen in Step 1

nohup python scripts/run.py --bench $B --methods eqmem,fluxmem,full --config configs/ablations/offline_$K.json \
    --out $EQMEM_RUNS/table2_offline --trace --no_token_maps --gpus $GPUS --workers_per_gpu $WPG \
    > $EQMEM_RUNS/logs/${B}_main.log 2>&1 &
```

This writes `eqmem`, `eqmem_perception`, `eqmem_memory`, `fluxmem` and `full` rows, which cover all five rows of the
table. When the log shows the score lines, run the same command once more to retry any errors. Then go back to
Step 1 with the next benchmark. If disk is short, delete `$EQMEM_DATA/<benchmark>` before downloading the next one,
but only after its run has finished.

Expected question counts per benchmark: videomme 2,700, mlvu 2,174, longvideobench 1,337.

**Notes**

- The offline protocol uses at most 1,024 frames at 64 tokens per frame. A full read is about 60k tokens per question.
  If the log shows CUDA out-of-memory errors with 2 workers per GPU, stop the run and tell us before switching to
  1 worker per GPU, because switching redoes finished questions (see Section 1).
- Run times for the offline benchmarks were never measured. Please note the start and end time of each run.

## 5. What to send back

```bash
cd $EQMEM_RUNS
tar -czf table2_results.tar.gz \
    table2_ovo table2_offline offline_dev \
    logs/table2_ovo_bwfw.log logs/offline_dev_*.log logs/offline_dev_*.txt logs/*_main.log \
    logs/offline_choice.txt logs/machine_info.txt \
    $EQMEM_ROOT/splits/offline_dev.json
```

Send `table2_results.tar.gz` along with:

- the start and end time of each run,
- the GPU model and how many GPUs you used, and the `--workers_per_gpu` value,
- any run that ended with a non-zero worker exit code or that needed restarts.

The paper numbers (E4: `scripts/report.py` and `scripts/make_paper_assets.py`) will be regenerated from these folders
together with the existing real-time rows.
