# source this at the start of every shell:  source /workspace/EQMem_final/env.sh
export EQMEM_ROOT=/workspace/EQMem_final
export EQMEM_DATA=/workspace/eqmem_data          # benchmarks (see experiments.md, E1)
export EQMEM_RUNS=/workspace/eqmem_runs          # rows, traces, logs of every run
export HF_HOME=/workspace/.hf_home
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
# the machine reports 96 cores but the container quota is 23: cap the thread pools, use at most 3 workers per GPU
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EQMEM_DECODE_THREADS=6
export EQMEM_VISION_CHUNK_GROUPS=1               # vision tower one temporal group at a time (the setting of the pilot)
source /venv/main/bin/activate 2>/dev/null
mkdir -p "$EQMEM_RUNS/logs"
cd "$EQMEM_ROOT"
