#!/usr/bin/env bash
# Upload the frozen STATE-GUARD v1 dataset to Hugging Face.
# Usage:
#   export HF_TOKEN="$hf_API_KEY"          # your write token
#   bash hf-release/dataset/upload.sh [proxy]
# Default proxy: http://127.0.0.1:7890 (set to "" for direct connection)
set -euo pipefail

PROXY="${1:-http://127.0.0.1:7890}"
REPO="jikehukai/state-guard-bench"
SRC="$(cd "$(dirname "$0")" && pwd)"

if [ -n "$PROXY" ]; then
  export HTTPS_PROXY="$PROXY" HTTP_PROXY="$PROXY"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
: "${HF_TOKEN:?Set HF_TOKEN to your Hugging Face write token first}"

python - "$SRC" "$REPO" <<'PY'
import sys, os, glob
from huggingface_hub import HfApi

src, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
files = ["README.md", "SCHEMA.md", "manifest_v1.json"] + \
        sorted(glob.glob(os.path.join(src, "*.jsonl")))
for f in files:
    name = os.path.basename(f)
    path = f if os.path.isabs(f) else os.path.join(src, name)
    api.upload_file(repo_id=repo, repo_type="dataset",
                    path_or_fileobj=path, path_in_repo=name)
    print("[ok]", name)
PY
echo "Dataset live at: https://huggingface.co/datasets/$REPO"
