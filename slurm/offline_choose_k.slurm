#!/bin/bash
#SBATCH --job-name=eqmem_choose_k
#SBATCH --output=/home/av354855/EQMEM/workspace/eqmem_runs/slurm/choose_k-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=90G

# Table 2, Run B, Step 1 (table2_remaining_runs.md, Section 4): choose EQ-Mem's read size K (memory_groups) on a
# ~300-question development subset of each offline benchmark. Only `eqmem` runs here; `full` and `fluxmem` do not depend
# on K. One job, one GPU: the benchmarks run one after another (videomme, then mlvu, then longvideobench).
#
# Submit:   sbatch slurm/offline_choose_k.slurm                       (all three benchmarks)
#   or      BENCHES="mlvu longvideobench" sbatch slurm/offline_choose_k.slurm   (a subset, e.g. to continue)
#
# Output: $EQMEM_RUNS/offline_dev/<bench>/eqmem_k{32,128,all}*/  and one report per benchmark and K in
#         $EQMEM_RUNS/logs/offline_dev_<bench>_<K>.txt. Then pick K per benchmark by the rule in Section 4 and write it to
#         $EQMEM_RUNS/logs/offline_choice.txt (e.g. `echo "videomme K=k128" >> ...`).
#
# Resume-safe: re-submit with the SAME WPG and finished questions are skipped (a finished benchmark costs only the
# question loading). Do not change WPG on resume.

set -euo pipefail
source /home/av354855/EQMEM/env.sh

BENCHES=${BENCHES:-"videomme mlvu longvideobench"}
KS=${KS:-"k32 k128 kall"}
WPG=${WPG:-2}                 # K=all reads up to ~512 groups, close to `full` in memory: 2 workers on an 80 GB GPU
GPUS=0                        # Slurm remaps the allocated GPU to index 0

# fit the thread pools to the 8 allocated CPUs (env.sh assumes a 23-core container)
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EQMEM_DECODE_THREADS=2

SPLIT=$EQMEM_ROOT/splits/offline_dev.json
mkdir -p "$EQMEM_RUNS/logs" "$EQMEM_RUNS/slurm"

echo "=== job $SLURM_JOB_ID on $(hostname)  benches=[$BENCHES]  Ks=[$KS]  gpus=$GPUS  wpg=$WPG  start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for B in $BENCHES; do
  LOG=$EQMEM_RUNS/logs/offline_dev_$B.log     # the name Section 5 of table2_remaining_runs.md packs
  echo "=== job $SLURM_JOB_ID  bench=$B  start $(date)" | tee -a "$LOG"

  # 1a. development subset: whole videos, shuffled with seed 0, until about 300 questions. Written once per benchmark
  #     and kept on resume.
  B=$B SPLIT=$SPLIT python - <<'EOF' 2>&1 | tee -a "$LOG"
import json, os, random, sys
sys.path.insert(0, "src")
from eqmem import bench
B, p = os.environ["B"], os.environ["SPLIT"]
d = json.load(open(p)) if os.path.exists(p) else {}
if B in d:
    print(f"{B}: development subset already in {p} ({len(d[B])} questions), kept")
    sys.exit(0)
qs = bench.load(B, os.environ["EQMEM_DATA"])
vids = sorted({q.video_id for q in qs}); random.Random(0).shuffle(vids)
keep, n = set(), 0
for v in vids:
    if n >= 300:
        break
    keep.add(v); n += sum(q.video_id == v for q in qs)
d[B] = [q.uid for q in qs if q.video_id in keep]
tmp = p + ".tmp"; json.dump(d, open(tmp, "w")); os.replace(tmp, p)
print(f"{B}: {len(d[B])} development questions from {len(keep)} videos -> {p}")
EOF

  # 1b. one eqmem run per candidate K on the subset
  for K in $KS; do
    echo "--- $B $K start $(date)" | tee -a "$LOG"
    python scripts/run.py --bench "$B" --methods eqmem --config "configs/ablations/offline_$K.json" --name "eqmem_$K" \
        --split "$SPLIT" --out "$EQMEM_RUNS/offline_dev" --gpus $GPUS --workers_per_gpu $WPG \
        2>&1 | tee -a "$LOG"
    echo "--- $B $K end $(date)" | tee -a "$LOG"
  done

  # 1c. one report per K, saved so the choice can be checked later
  for K in $KS; do
    python scripts/report.py --run "$EQMEM_RUNS/offline_dev" --bench "$B" --name "eqmem_$K" \
        2>&1 | tee "$EQMEM_RUNS/logs/offline_dev_${B}_$K.txt"
  done

  echo "=== job $SLURM_JOB_ID  bench=$B  end $(date)  -> compare the EQ rows in logs/offline_dev_${B}_*.txt" | tee -a "$LOG"
done

echo "=== job $SLURM_JOB_ID end $(date)"
