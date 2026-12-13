#!/bin/bash
# p2b-2 TinyBERT matrix launcher: 2 traindata x 2 featmode x 5 seeds = 20 runs,
# 8 GPUs round-robin, 8 concurrent per wave. Usage:
#   cd /home/root/zhongshan/quantumIOT/paper6_iiot_agent_bench
#   nohup bash train/run_p2b2_matrix.sh > /tmp/p2b2_matrix.log 2>&1 &
set -u
cd "$(dirname "$0")/.."

PY=/home/root/miniconda3/envs/nnunet/bin/python
RUN_ROOT=results/run_p2b2_tinybert_1.0

# sanity: GPU must be visible, else abort before wasting a run
if ! $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "[ABORT] torch.cuda.is_available()=False — run this from the GPU shell, not a CPU-only session"
  exit 1
fi

# kill leftovers from earlier attempts
pkill -9 -f train_tinybert_p2b2.py 2>/dev/null; sleep 1

# NOTE: resume-safe — completed runs (metrics.json present) are skipped below.
# Invalid CPU-fallback dirs must be quarantined manually, NOT by a blanket mv.

i=0
for td in ours wildguard; do
  for fm in instr instr_ctx; do
    for sd in 42 43 44 45 46; do
      if [ -f "$RUN_ROOT/${td}_${fm}_s${sd}/metrics.json" ]; then
        echo "[skip] $td/$fm/s$sd already done (resume)"
        i=$(( i + 1 ))
        continue
      fi
      gpu=$(( i % 8 ))
      echo "[launch] gpu=$gpu $td/$fm/s$sd  $(date +%H:%M:%S)"
      CUDA_VISIBLE_DEVICES=$gpu $PY train/train_tinybert_p2b2.py \
        --traindata "$td" --featmode "$fm" --seed "$sd" --run-root "$RUN_ROOT" \
        > "/tmp/p2b2_${td}_${fm}_s${sd}.log" 2>&1 &
      i=$(( i + 1 ))
      if [ $(( i % 8 )) -eq 0 ]; then wait; fi
    done
  done
done
wait

echo "[verify] done-runs: $(grep -l '\[done\]' /tmp/p2b2_*_s4*.log 2>/dev/null | wc -l) / 20"
grep -h '"gpu"' "$RUN_ROOT"/*/config.json 2>/dev/null | sort | uniq -c
echo "[verify] finished at $(date)"
