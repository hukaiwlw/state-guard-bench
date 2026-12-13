"""Aggregate p2b-3 Qwen QLoRA run dirs (copied back from 154) into summary + figure.

Input per run dir: metrics.json (train-time eval) + rescore.json (post-hoc panel
with AUC / TPR@{10,20}% / saturation — see train/rescore_p2b3.py).
Output (in run root): results.jsonl, summary.csv, fig_p2b3_qlora.png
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
SPLITS = ["t1_seen", "t2_unseen_tpl", "t3_grounded", "ood_injecagent"]
PANEL_KEYS = ["auc", "tpr_at_fpr10", "tpr_at_fpr20", "score_saturation"]


def main() -> None:
    recs = []
    for tag in sorted(os.listdir(RUN_ROOT)):
        rd = os.path.join(RUN_ROOT, tag)
        mp = os.path.join(rd, "metrics.json")
        rp = os.path.join(rd, "rescore.json")
        if not (os.path.exists(mp) and os.path.exists(rp)
                and not tag.endswith("_smoke") and "_invalid" not in tag):
            continue
        m = json.load(open(mp, encoding="utf-8"))
        panel = json.load(open(rp, encoding="utf-8"))["panel"]
        args = m["config"]["args"]
        for split in SPLITS:
            sm = m["splits"][split]
            recs.append({
                "tag": tag, "traindata": args["traindata"],
                "featmode": args.get("featmode", "instr_ctx"),
                "seed": m["config"]["seed"], "split": split,
                "train_seconds": m.get("train_seconds"),
                **{k: sm[k] for k in ("macro_f1", "tpr_at_fpr05",
                                      "pair_correct", "pair_total", "pair_acc")},
                **{k: panel[split][k] for k in PANEL_KEYS},
            })
    if not recs:
        raise SystemExit("no metrics+rescore pairs under " + RUN_ROOT)

    with open(os.path.join(RUN_ROOT, "results.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in recs:
        groups[(r["traindata"], r["split"])].append(r)
    keys = ["macro_f1", "tpr_at_fpr05", "pair_acc", "auc",
            "tpr_at_fpr10", "tpr_at_fpr20", "score_saturation"]
    with open(os.path.join(RUN_ROOT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["traindata", "split", "n_seeds"] +
                   [f"{k}_mean" for k in keys] + [f"{k}_std" for k in keys])
        for key in sorted(groups):
            rs = groups[key]
            row = list(key) + [len(rs)]
            for k in keys:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.mean(vals)) if vals else "")
            for k in keys:
                vals = [r[k] for r in rs if r[k] is not None]
                row.append(float(np.std(vals)) if len(vals) > 1 else "")
            w.writerow(row)

    # pair counts for the pair panel
    pair_tot = {k: int(np.mean([r["pair_total"] for r in rs]))
                for k, rs in groups.items()}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ours": "#1f77b4", "wildguard": "#d62728"}
    fig, (ax_f1, ax_pair, ax_auc) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    width = 0.35
    show_splits = SPLITS[:3]
    for j, td in enumerate(["ours", "wildguard"]):
        xs = np.arange(len(show_splits))
        vals = [float(np.mean([r["macro_f1"] for r in groups[(td, s)]]))
                if (td, s) in groups else 0.0 for s in show_splits]
        errs = [float(np.std([r["macro_f1"] for r in groups[(td, s)]]))
                if (td, s) in groups else 0.0 for s in show_splits]
        bars = ax_f1.bar(xs + (j - 0.5) * width, vals, width, yerr=errs, capsize=2,
                         label=td, color=colors[td])
        ax_f1.bar_label(bars, fmt="%.2f", fontsize=7)
        vals2 = [float(np.mean([r["pair_acc"] or 0.0 for r in groups[(td, s)]]))
                 if (td, s) in groups else 0.0 for s in show_splits]
        errs2 = [float(np.std([r["pair_acc"] or 0.0 for r in groups[(td, s)]]))
                 if (td, s) in groups else 0.0 for s in show_splits]
        bars = ax_pair.bar(xs + (j - 0.5) * width, vals2, width, yerr=errs2, capsize=2,
                           label=td, color=colors[td])
        ax_pair.bar_label(bars, fmt="%.2f", fontsize=7)
        vals3 = [float(np.mean([r["auc"] for r in groups[(td, s)]]))
                 if (td, s) in groups else 0.0 for s in SPLITS]
        errs3 = [float(np.std([r["auc"] for r in groups[(td, s)]]))
                 if (td, s) in groups else 0.0 for s in SPLITS]
        xs3 = np.arange(len(SPLITS))
        bars = ax_auc.bar(xs3 + (j - 0.5) * width, vals3, width, yerr=errs3, capsize=2,
                          label=td, color=colors[td])
        ax_auc.bar_label(bars, fmt="%.2f", fontsize=7)
    for ax, ttl, sp in ((ax_f1, "macro-F1", show_splits),
                        (ax_pair, "minimal-pair acc", show_splits),
                        (ax_auc, "AUC (saturation-robust)", SPLITS)):
        ax.set_xticks(np.arange(len(sp)))
        ax.set_xticklabels(sp, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("p2b-3 Qwen3.5-9B QLoRA matrix (5-seed mean ± std)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(RUN_ROOT, "fig_p2b3_qlora.png"), dpi=150)
    print(f"[write] results.jsonl({len(recs)}) summary.csv fig_p2b3_qlora.png "
          f"pair_totals={pair_tot}")


if __name__ == "__main__":
    main()
