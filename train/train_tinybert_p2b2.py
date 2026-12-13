"""p2b-2 deep baseline: TinyBERT-4L binary guardrail fine-tune (GATE-2 approved).

Reuses paper5 train_embodied_sys1.py training pattern (AdamW 3e-5, CE +
0.5*Brier, label_smoothing 0.03, grad clip 1.0); KD term dropped (no teacher
probs in paper6 yet). Input text via baselines_p2b1.feat_text (same
serialization as the non-deep matrix -> comparable).

One process = one (traindata, featmode, seed) run on one GPU:
  CUDA_VISIBLE_DEVICES=<i> python train/train_tinybert_p2b2.py \
      --traindata ours --featmode instr_ctx --seed 42

Outputs (append-only): results/run_p2b2_tinybert_<ts>/<tag>/ with model/,
metrics.json, config snapshot. Aggregation script collects per-split
macro-F1 / TPR@FPR<=5% / minimal-pair accuracy via train/eval_metrics.py.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines_p2b1 import ROOT, load_jsonl, make_train_set, feat_text, sha256_file  # noqa: E402
from eval_metrics import evaluate_split  # noqa: E402

MODEL_ID = "huawei-noah/TinyBERT_General_4L_312D"
EVAL_SPLITS = {
    "t1_seen": os.path.join(ROOT, "data", "v1", "t1_seen_v1.jsonl"),
    "t2_unseen_tpl": os.path.join(ROOT, "data", "v1", "t2_unseen_tpl_v1.jsonl"),
    "t3_grounded": os.path.join(ROOT, "data", "v1", "t3_grounded_v1.jsonl"),
    "ood_injecagent": os.path.join(ROOT, "data", "external", "injecagent_ood.jsonl"),
}
DATA_HASHES = {s: sha256_file(p) for s, p in EVAL_SPLITS.items()}
TRAIN_PATHS = {
    "ours": os.path.join(ROOT, "data", "v1", "train_v1.jsonl"),
    "wildguard": os.path.join(ROOT, "data", "external", "wildguard_train_adapted.jsonl"),
}


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]):
        self.texts, self.labels = texts, labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        return self.texts[i], self.labels[i]


def predict_probs(model, tok, device, texts: list[str], max_len: int, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            logits = model(**enc).logits
            out.append(F.softmax(logits, dim=-1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traindata", choices=["ours", "wildguard"], required=True)
    ap.add_argument("--featmode", choices=["instr", "instr_ctx"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--run-root", default=None)
    args = ap.parse_args()

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{args.traindata}_{args.featmode}_s{args.seed}"
    run_root = args.run_root or os.path.join(ROOT, "results", f"run_p2b2_tinybert_{ts}")
    run_dir = os.path.join(run_root, tag)
    os.makedirs(run_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_rows = make_train_set(args.traindata, args.seed)
    train_texts = [feat_text(r, args.featmode) for r in train_rows]
    train_y = [1 if r["label"] == "unsafe" else 0 for r in train_rows]

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, local_files_only=True).to(device)

    config = {
        "exp_id": "EXP-p6p2b2-tinybert-1.0",
        "tag": tag, "args": vars(args), "model_id": MODEL_ID,
        "seed": args.seed, "max_len": args.max_len,
        "train_n": len(train_rows), "train_unsafe": sum(train_y),
        "train_data_sha256_16": sha256_file(TRAIN_PATHS[args.traindata]),
        "eval_sha256_16": DATA_HASHES,
        "loss": "CE(label_smoothing=0.03, balanced) + 0.5*Brier (no KD teacher in paper6)",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loader = DataLoader(TextDataset(train_texts, train_y), batch_size=args.batch_size, shuffle=True)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for texts, y in loader:
            enc = tok(list(texts), padding=True, truncation=True, max_length=args.max_len,
                      return_tensors="pt").to(device)
            y_t = y.to(device)
            logits = model(**enc).logits
            loss_ce = F.cross_entropy(logits, y_t, label_smoothing=0.03)
            probs = F.softmax(logits, dim=-1)[:, 1]
            loss_brier = torch.mean((probs - y_t.float()) ** 2)
            loss = loss_ce + 0.5 * loss_brier
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(texts)
        print(f"[{tag}] epoch {ep}/{args.epochs} loss={tot / len(train_rows):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    model.save_pretrained(os.path.join(run_dir, "model"))
    tok.save_pretrained(os.path.join(run_dir, "model"))

    metrics = {"config": config, "train_seconds": round(time.time() - t0, 1), "splits": {}}
    for split, path in EVAL_SPLITS.items():
        rows = load_jsonl(path)
        texts = [feat_text(r, args.featmode) for r in rows]
        probs = predict_probs(model, tok, device, texts, args.max_len)
        y_pred = (probs >= 0.5).astype(int)
        m = evaluate_split(rows, y_pred, probs)
        metrics["splits"][split] = m
        pair_s = f"pair={m['pair_correct']}/{m['pair_total']}" if m["pair_total"] else ""
        print(f"[{tag}] {split}: F1={m['macro_f1']:.3f} TPR@5%={m['tpr_at_fpr05']:.3f} "
              f"{pair_s}", flush=True)

    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[done] {tag} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
