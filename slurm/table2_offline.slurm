#!/bin/bash
#SBATCH --job-name=eqmem_table2_offline
#SBATCH --output=/home/av354855/EQMEM/workspace/eqmem_runs/slurm/table2_offline-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=90G

# Table 2, Run B, Step 2 (table2_remaining_runs.md, Section 4): the FULL offline benchmarks with every method.
# One launch per benchmark with --methods eqmem,fluxmem,full (each video decoded once) writes all five Table 2 rows:
#   eqmem -> eqmem, eqmem_perception (last 4 frames), eqmem_memory      fluxmem -> fluxmem      full -> full
# EQ-Mem's read size K per benchmark is read from logs/offline_choice.txt (written after Step 1, slurm/offline_choose_k.slurm).
#
# Submit:   sbatch slurm/table2_offline.slurm                                 (all three, one after another, one GPU)
#   or      BENCHES=videomme       sbatch slurm/table2_offline.slurm          (one benchmark per job, to run them
#           BENCHES=mlvu           sbatch slurm/table2_offline.slurm           in parallel on three GPUs; never two
#           BENCHES=longvideobench sbatch slurm/table2_offline.slurm           jobs on the SAME benchmark at once)
#
# Resume-safe: re-submit with the SAME BENCHES-to-job assignment and the SAME WPG and finished questions are skipped.
# Do not change WPG on resume: worker k only reads its own shard_k.jsonl. If the log shows CUDA out-of-memory errors with
# WPG=2, stop and decide before switching to WPG=1 (it redoes finished questions).

set -euo pipefail
source /home/av354855/EQMEM/env.sh

BENCHES=${BENCHES:-"videomme mlvu longvideobench"}
WPG=${WPG:-2}                 # `full` reads ~60k tokens offline: 2 workers on an 80 GB GPU
GPUS=0                        # Slurm remaps the allocated GPU to index 0
CHOICE=$EQMEM_RUNS/logs/offline_choice.txt
OUT=$EQMEM_RUNS/table2_offline

# fit the thread pools to the 8 allocated CPUs (env.sh assumes a 23-core container)
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EQMEM_DECODE_THREADS=2

mkdir -p "$EQMEM_RUNS/logs" "$EQMEM_RUNS/slurm"

# check every benchmark has a recorded K before spending GPU time
declare -A KOF
for B in $BENCHES; do
  K=$(awk -v b="$B" '$1 == b { sub("K=", "", $2); k = $2 } END { print k }' "$CHOICE" 2>/dev/null || true)
  [[ -n "$K" && -f "$EQMEM_ROOT/configs/ablations/offline_$K.json" ]] \
      || { echo "no valid K for $B in $CHOICE (expected a line like '$B K=kall')"; exit 1; }
  KOF[$B]=$K
done

echo "=== job $SLURM_JOB_ID on $(hostname)  benches=[$BENCHES]  gpus=$GPUS  wpg=$WPG  start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for B in $BENCHES; do
  K=${KOF[$B]}
  LOG=$EQMEM_RUNS/logs/${B}_main.log          # the name Section 5 of table2_remaining_runs.md packs
  # pass 1 runs everything; pass 2 retries only the questions that errored in pass 1 (finished ones are skipped)
  for PASS in 1 2; do
    echo "=== job $SLURM_JOB_ID  bench=$B  K=$K  pass $PASS  start $(date)" | tee -a "$LOG"
    python scripts/run.py --bench "$B" --methods eqmem,fluxmem,full --config "configs/ablations/offline_$K.json" \
        --out "$OUT" --trace --no_token_maps --gpus $GPUS --workers_per_gpu $WPG \
        2>&1 | tee -a "$LOG"
    echo "=== job $SLURM_JOB_ID  bench=$B  K=$K  pass $PASS  end $(date)" | tee -a "$LOG"
  done
done

echo "=== job $SLURM_JOB_ID end $(date)"
