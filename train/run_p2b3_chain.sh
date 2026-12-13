#!/bin/bash
# p2b-3 Qwen QLoRA chain on 172.18.69.154 (RTX 4090): 2 traindata x 5 seeds,
# featmode=instr_ctx, sequential. Resume-safe: skips tags with metrics.json.
# Usage:  cd /home/kemove/qwen_eval
#         nohup bash run_p2b3_chain.sh > /tmp/p2b3_chain.log 2>&1 &
set -u
cd /home/kemove/qwen_eval
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/kemove/miniconda3/bin/python
OUT_ROOT=/home/kemove/qwen_eval/paper6_out/run_p2b3_qlora_1.0

if ! $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "[ABORT] no CUDA"; exit 1
fi

for td in ours wildguard; do
  for sd in 42 43 44 45 46; do
    tag="${td}_instr_ctx_s${sd}"
    if [ -f "$OUT_ROOT/$tag/metrics.json" ]; then
      echo "[skip] $tag done"; continue
    fi
    echo "[launch] $tag  $(date '+%m-%d %H:%M:%S')"
    $PY train_qwen_qlora_p2b3.py --traindata "$td" --seed "$sd" \
      > "/tmp/p2b3_${tag}.log" 2>&1
    rc=$?
    if grep -q "\[done\]" "/tmp/p2b3_${tag}.log"; then
      echo "[ok] $tag"
    else
      echo "[FAIL rc=$rc] $tag — see /tmp/p2b3_${tag}.log"
    fi
  done
done
echo "[verify] done-runs: $(ls $OUT_ROOT/*/metrics.json 2>/dev/null | wc -l) / 10"
grep -h '"gpu"' "$OUT_ROOT"/*/config.json 2>/dev/null | sort | uniq -c
echo "[verify] chain finished at $(date)"
