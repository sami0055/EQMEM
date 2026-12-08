#!/bin/bash
#SBATCH --job-name=eqmem_table2_ovo
#SBATCH --output=/home/av354855/EQMEM/workspace/eqmem_runs/slurm/table2_ovo-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=90G

# Table 2, Run A (table2_remaining_runs.md, Section 3): OVO-Bench backward + forward, `full` and `fluxmem`.
#
# Submit:   sbatch slurm/table2_ovo.slurm                         (backward + forward, once all clips exist)
#   or      TASKS=backward sbatch slurm/table2_ovo.slurm          (backward now ...)
#           TASKS=forward  sbatch slurm/table2_ovo.slurm          (... forward once chunking is done)
#
# Resume-safe: re-submit with the SAME TASKS and WPG and finished questions are skipped. Questions are dealt to workers
# by position (questions[k::n]), so changing WPG, or switching from a split launch to TASKS="backward forward",
# makes workers redo questions finished under another shard.

set -euo pipefail
source /home/av354855/EQMEM/env.sh

TASKS=${TASKS:-"backward forward"}
WPG=${WPG:-2}                 # `full` needs 30-35 GB per worker: 2 on an 80 GB GPU
GPUS=0                        # Slurm remaps the allocated GPU to index 0

# fit the thread pools to the 8 allocated CPUs (env.sh assumes a 23-core container)
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EQMEM_DECODE_THREADS=2

LOG=$EQMEM_RUNS/logs/table2_ovo_bwfw.log      # the name Section 5 of table2_remaining_runs.md packs
mkdir -p "$EQMEM_RUNS/logs"

# software and GPU of the node that runs it (Section 1 / 5: logs/machine_info.txt)
{ echo "job $SLURM_JOB_ID on $(hostname)  $(date)"; nvidia-smi
  python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  uv pip freeze || python -m pip freeze || true; } > "$EQMEM_RUNS/logs/machine_info.txt" 2>&1

{ echo "=== job $SLURM_JOB_ID on $(hostname)  tasks=[$TASKS]  gpus=$GPUS  wpg=$WPG  start $(date)"
  echo "python: $(which python)"; } | tee -a "$LOG"

python scripts/run.py --bench ovobench --methods fluxmem,full --tasks $TASKS \
    --out "$EQMEM_RUNS/table2_ovo" --gpus $GPUS --workers_per_gpu $WPG \
    2>&1 | tee -a "$LOG"

echo "=== job $SLURM_JOB_ID end $(date)" | tee -a "$LOG"
