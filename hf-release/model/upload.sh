#!/usr/bin/env bash
# Upload the STATE-GUARD 9B QLoRA guardrail adapter to Hugging Face.
# Prereq: the adapter has been fetched from the training server, e.g.
#   rsync -avz kemove@172.18.69.154:/home/kemove/qwen_eval/paper6_out/run_p2b3_qlora_1.0/ours_instr_ctx_s42/adapter/ hf-release/model/adapter/
# Usage:
#   export HF_TOKEN="$hf_API_KEY"
#   bash hf-release/model/upload.sh [proxy]
set -euo pipefail

PROXY="${1:-http://127.0.0.1:7890}"
REPO="jikehukai/state-guard-qwen3.5-9b-lora"
DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -n "$PROXY" ]; then
  export HTTPS_PROXY="$PROXY" HTTP_PROXY="$PROXY"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
: "${HF_TOKEN:?Set HF_TOKEN to your Hugging Face write token first}"

python - "$DIR" "$REPO" <<'PY'
import sys, os
from huggingface_hub import HfApi

d, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=os.path.join(d, "adapter"),
                  repo_type="model")
api.upload_file(repo_id=repo, repo_type="model",
                path_or_fileobj=os.path.join(d, "README.md"),
                path_in_repo="README.md")
print("[ok] adapter + card uploaded")
PY
echo "Model live at: https://huggingface.co/$REPO"
