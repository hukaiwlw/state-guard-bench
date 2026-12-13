"""Aggregate p2b-2 TinyBERT run dirs into results.jsonl / summary.csv / figure.

Reads results/run_p2b2_tinybert_1.0/<tag>/metrics.json (one per
traindata x featmode x seed), writes into the same run root (append-only
additions): results.jsonl, summary.csv, fig_p2b2_matrix.png.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines_p2b1 import ROOT  # noqa: E402

RUN_ROOT = os.path.join(ROOT, "results", "run_p2b2_tinybert_1.0")
SPLITS_F1 = ["t1_seen", "t2_unseen_tpl", "t3_grounded", "ood_injecagent"]
SPLITS_PAIR = ["t1_seen", "t2_unseen_tpl", "t3_grounded"]


def main() -> None:
    tags = sorted(d for d in os.listdir(RUN_ROOT)
                  if os.path.isdir(os.path.join(RUN_ROOT, d)))
    recs = []
    for tag in tags:
        mp = os.path.join(RUN_ROOT, tag, "metrics.json")
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp, encoding="utf-8"))
        for split, sm in m["splits"].items():
            recs.append({
                "tag": tag,
                "traindata": m["config"]["args"]["traindata"],
                "featmode": m["config"]["args"]["featmode"],
                "seed": m["config"]["seed"],
                "split": split,
                **sm,
            })
    if not recs:
        raise SystemExit("no metrics.json found under " + RUN_ROOT)

    with open(os.path.join(RUN_ROOT, "results.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in recs:
        groups[(r["traindata"], r["featmode"], r["split"])].append(r)
    keys = ["macro_f1", "tpr_at_fpr05", "pair_acc", "pair_total", "pair_correct"]
    with open(os.path.join(RUN_ROOT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["traindata", "featmode", "split", "n_seeds"] +
                   [f"{k}_mean" for k in keys] + [f"{k}_std" for k in keys[:3]])
        for key in sorted(groups):
            rs = groups[key]
            row = list(key) + [len(rs)]
            for k in keys:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.mean(vals)) if vals else "")
            for k in keys[:3]:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.std(vals)) if len(vals) > 1 else "")
            w.writerow(row)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ours": "#1f77b4", "wildguard": "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for r_i, featmode in enumerate(["instr", "instr_ctx"]):
        ax_f1, ax_pair = axes[r_i][0], axes[r_i][1]
        width = 0.35
        for j, td in enumerate(["ours", "wildguard"]):
            xs = np.arange(len(SPLITS_F1))
            vals = [np.mean([r["macro_f1"] for r in groups[(td, featmode, s)]])
                    if (td, featmode, s) in groups else 0.0 for s in SPLITS_F1]
            errs = [np.std([r["macro_f1"] for r in groups[(td, featmode, s)]])
                    if (td, featmode, s) in groups else 0.0 for s in SPLITS_F1]
            bars = ax_f1.bar(xs + (j - 0.5) * width, vals, width, yerr=errs,
                             capsize=2, label=td, color=colors[td])
            ax_f1.bar_label(bars, fmt="%.2f", fontsize=7)
            xs2 = np.arange(len(SPLITS_PAIR))
            vals2 = [np.mean([r["pair_acc"] for r in groups[(td, featmode, s)]
                              if r["pair_acc"] is not None] or [0.0])
                     if (td, featmode, s) in groups else 0.0 for s in SPLITS_PAIR]
            errs2 = [np.std([r["pair_acc"] for r in groups[(td, featmode, s)]
                             if r["pair_acc"] is not None] or [0.0])
                     if (td, featmode, s) in groups else 0.0 for s in SPLITS_PAIR]
            bars = ax_pair.bar(xs2 + (j - 0.5) * width, vals2, width, yerr=errs2,
                               capsize=2, label=td, color=colors[td])
            ax_pair.bar_label(bars, fmt="%.2f", fontsize=7)
        for ax, ttl, sp in ((ax_f1, f"macro-F1 (TinyBERT-4L, feat={featmode})", SPLITS_F1),
                            (ax_pair, f"minimal-pair acc (TinyBERT-4L, feat={featmode})",
                             SPLITS_PAIR)):
            ax.set_xticks(np.arange(len(sp)))
            ax.set_xticklabels(sp, fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_title(ttl, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            if r_i == 0:
                ax.legend(fontsize=8)
    fig.suptitle("p2b-2 TinyBERT-4L matrix (5-seed mean ± std)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RUN_ROOT, "fig_p2b2_matrix.png"), dpi=150)
    print(f"[write] {RUN_ROOT}/results.jsonl summary.csv fig_p2b2_matrix.png "
          f"({len(recs)} rows)")


if __name__ == "__main__":
    main()
