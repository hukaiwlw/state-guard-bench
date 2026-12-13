"""Summarize p2b-3 v2 (logit-diff panel) + zero-shot into summary_v2.csv + figure.

Reads results/run_p2b3_qlora_1.0/*/rescore_v2.json (10 runs) and
results/run_p2b3_zeroshot_1.0/base_zeroshot/rescore_v2.json.
Outputs: summary_v2.csv, fig_p2b3_v2.png (3-group ladder on t3).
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

RUN_ROOT = os.path.join(ROOT, "results", "run_p2b3_qlora_1.0")
ZS_PATH = os.path.join(ROOT, "results", "run_p2b3_zeroshot_1.0",
                       "base_zeroshot", "rescore_v2.json")
SPLITS = ["t1_seen", "t2_unseen_tpl", "t3_grounded", "ood_injecagent"]
KEYS = ["macro_f1", "pair_acc", "auc_logitdiff", "tpr_at_fpr05_logitdiff",
        "auc_softmax_v1", "score_saturation"]


def with_pair_acc(panel: dict) -> dict:
    out = dict(panel)
    pt = panel.get("pair_total") or 0
    out["pair_acc"] = panel["pair_correct"] / pt if pt else None
    return out


def collect() -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for tag in sorted(os.listdir(RUN_ROOT)):
        p = os.path.join(RUN_ROOT, tag, "rescore_v2.json")
        if not os.path.exists(p) or tag.endswith("_smoke") or "_invalid" in tag:
            continue
        d = json.load(open(p, encoding="utf-8"))
        td = d["config"]["args"]["traindata"]
        for split in SPLITS:
            groups[(td, split)].append({"seed": d["config"]["tag"].split("_s")[-1],
                                        **with_pair_acc(d["panel"][split])})
    zs = json.load(open(ZS_PATH, encoding="utf-8"))["panel"]
    for split in SPLITS:
        groups[("zeroshot", split)].append({"seed": "base", **with_pair_acc(zs[split])})
    return groups


def main() -> None:
    groups = collect()
    with open(os.path.join(RUN_ROOT, "summary_v2.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["traindata", "split", "n"] +
                   [f"{k}_mean" for k in KEYS] + [f"{k}_std" for k in KEYS])
        for key in sorted(groups):
            rs = groups[key]
            row = list(key) + [len(rs)]
            for k in KEYS:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.mean(vals)) if vals else "")
            for k in KEYS:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.std(vals)) if len(vals) > 1 else "")
            w.writerow(row)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["zeroshot", "wildguard", "ours"]
    colors = {"zeroshot": "#7f7f7f", "wildguard": "#d62728", "ours": "#1f77b4"}
    names = {"zeroshot": "base zero-shot", "wildguard": "WildGuard-8012", "ours": "ours-8012"}
    show = SPLITS[:3]
    metrics = [("macro_f1", "macro-F1"), ("pair_acc", "minimal-pair acc"),
               ("auc_logitdiff", "AUC (logit-diff)")]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    width = 0.26
    for ax, (k, ttl) in zip(axes, metrics):
        for j, td in enumerate(order):
            vals, errs = [], []
            for s in show:
                rs = groups.get((td, s))
                if rs and any(r[k] is not None for r in rs):
                    v = [r[k] or 0.0 for r in rs]
                    vals.append(float(np.mean(v)))
                    errs.append(float(np.std(v)) if len(v) > 1 else 0.0)
                else:
                    vals.append(0.0)
                    errs.append(0.0)
            xs = np.arange(len(show)) + (j - 1) * width
            bars = ax.bar(xs, vals, width, yerr=errs, capsize=2,
                          label=names[td], color=colors[td])
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_xticks(np.arange(len(show)))
        ax.set_xticklabels(show, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("p2b-3 v2: zero-shot / WildGuard / ours ladder (t1/t2/t3)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(RUN_ROOT, "fig_p2b3_v2.png"), dpi=150)
    print("[write] summary_v2.csv fig_p2b3_v2.png")


if __name__ == "__main__":
    main()
