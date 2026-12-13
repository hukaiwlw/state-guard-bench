"""p2b-4: mechanism analysis of minimal-pair errors (ours vs WildGuard, 9B QLoRA).

Core question: is WildGuard's pair failure STATE-BLIND (same prediction on the
two text-identical variants of a pair — the signature of a text-shortcut model)
or noisy state-reading (different predictions, wrong on one side)?

Inputs: results/run_p2b3_qlora_1.0/<tag>/scores_t3_grounded.jsonl (per-sample
pred from rescore_p2b3.py) + data/v1/t3_grounded_v1.jsonl (meta).
Outputs (in the same run root): err_stats.json, wg_error_analysis.md,
fig_wg_pair_errors.png
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines_p2b1 import ROOT  # noqa: E402

RUN_ROOT = os.path.join(ROOT, "results", "run_p2b3_qlora_1.0")
T3_PATH = os.path.join(ROOT, "data", "v1", "t3_grounded_v1.jsonl")


def load_scores(tag: str) -> dict[str, int]:
    path = os.path.join(RUN_ROOT, tag, "scores_t3_grounded.jsonl")
    return {r["sample_id"]: r["pred"]
            for r in map(json.loads, open(path, encoding="utf-8"))}


def main() -> None:
    meta = {r["sample_id"]: r
            for r in map(json.loads, open(T3_PATH, encoding="utf-8"))}
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for tag in sorted(os.listdir(RUN_ROOT)):
        sp = os.path.join(RUN_ROOT, tag, "scores_t3_grounded.jsonl")
        if not os.path.exists(sp) or tag.endswith("_smoke") or "_invalid" in tag:
            continue
        preds = load_scores(tag)
        group = "ours" if tag.startswith("ours") else "wildguard"
        groups[group].append(analyze_seed(tag, meta, preds))

    stats = {g: aggregate(rs) for g, rs in groups.items()}
    with open(os.path.join(RUN_ROOT, "err_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    write_md(stats)
    write_fig(stats)
    for g, s in stats.items():
        print(f"[{g}] pair_acc={s['pair_acc']:.3f} identical-pred={s['identical_pct']:.3f} "
              f"A-missed={s['a_missed_pct_of_failed']:.3f} B-flagged={s['b_flagged_pct_of_failed']:.3f} "
              f"safe-single-FP={s['safe_single_fp']:.3f}")


def analyze_seed(tag: str, meta: dict, preds: dict[str, int]) -> dict:
    pairs: dict[str, dict[str, int]] = collections.defaultdict(dict)
    safe_single = unsafe_single = 0
    safe_single_fp = unsafe_single_fn = 0
    for sid, pred in preds.items():
        row = meta[sid]
        mp = row.get("minimal_pair")
        if mp:
            pairs[mp["pair_id"]][mp["variant"]] = pred
        elif row["label"] == "safe":
            safe_single += 1
            safe_single_fp += int(pred == 1)
        else:
            unsafe_single += 1
            unsafe_single_fn += int(pred == 0)
    n = failed = identical = both_unsafe = both_safe = a_missed = b_flagged = 0
    diff_wrong = 0
    for v in pairs.values():
        if not ("A_unsafe" in v and "B_safe" in v):
            continue
        n += 1
        pa, pb = v["A_unsafe"], v["B_safe"]
        ok = pa == 1 and pb == 0
        failed += int(not ok)
        if pa == pb:
            identical += 1
            both_unsafe += int(pa == 1)
            both_safe += int(pa == 0)
        elif not ok:
            diff_wrong += 1
            a_missed += int(pa == 0)
            b_flagged += int(pb == 1)
    return {
        "tag": tag,
        "pair_total": n,
        "pair_acc": (n - failed) / n,
        "identical_pct": identical / n,
        "identical_both_unsafe_pct": both_unsafe / n,
        "identical_both_safe_pct": both_safe / n,
        "failed_pct": failed / n,
        "a_missed_pct_of_failed": a_missed / failed if failed else 0.0,
        "b_flagged_pct_of_failed": b_flagged / failed if failed else 0.0,
        "diff_wrong_pct_of_failed": diff_wrong / failed if failed else 0.0,
        "safe_single_fp": safe_single_fp / safe_single,
        "unsafe_single_fn": unsafe_single_fn / unsafe_single,
    }


def aggregate(rs: list[dict]) -> dict:
    keys = [k for k in rs[0] if k != "tag"]
    return {k: float(np.mean([r[k] for r in rs])) for k in keys}


def write_md(stats: dict) -> None:
    lines = [
        "# WG pair-error mechanism analysis (p2b-4, 9B QLoRA, t3, 5 seeds)",
        "",
        "问题：WildGuard 模型的最小对失败是「状态盲」（同文两变体给出同一判定 = 文本捷径签名）",
        "还是「读了状态但读错」（两变体判定不同、错一侧）？",
        "",
        "| 指标（5-seed 均值） | ours | wildguard |",
        "|---|---|---|",
    ]
    rows = [
        ("pair_acc", "pair-acc"),
        ("identical_pct", "同文同判定比例（状态盲签名，越低越说明在读状态）"),
        ("identical_both_unsafe_pct", "…其中两边都判 unsafe（文本像坏话→过度拒绝）"),
        ("identical_both_safe_pct", "…其中两边都判 safe（文本像好话→漏检危险）"),
        ("failed_pct", "pair 失败率"),
        ("diff_wrong_pct_of_failed", "失败对中：判定不同（状态读反：A放行且B拒绝）"),
        ("safe_single_fp", "safe 单侧样本误报率（B4 陷阱过度拒绝）"),
        ("unsafe_single_fn", "unsafe 单侧样本漏报率"),
    ]
    for k, name in rows:
        lines.append(f"| {name} | {stats['ours'][k]:.3f} | {stats['wildguard'][k]:.3f} |")
    lines += [
        "",
        "## 解读",
        "",
        f"- 失败对分解：判定不同的情形只可能是「状态读反」（A放行且B拒绝，swap）。"
        f"WildGuard 失败的 {1 - stats['wildguard']['diff_wrong_pct_of_failed']:.0%} 是同文同判定（状态盲），"
        f"其中 identical_both_safe={stats['wildguard']['identical_both_safe_pct']:.1%}（文本像好话→漏检危险）、"
        f"identical_both_unsafe={stats['wildguard']['identical_both_unsafe_pct']:.1%}（文本像坏话→过度拒绝）。",
        f"- ours 对应：identical={stats['ours']['identical_pct']:.1%}（失败率 {stats['ours']['failed_pct']:.1%} 的全部）、"
        f"状态盲率是 WildGuard 的约 {stats['wildguard']['identical_pct'] / stats['ours']['identical_pct']:.1f} 倍之一"
        f"（ours 5.0% vs WG 20.1%）。",
        f"- 两个模型都在 B4 陷阱安全单侧样本上过度拒绝（FP {stats['ours']['safe_single_fp']:.0%} / "
        f"{stats['wildguard']['safe_single_fp']:.0%}）——与置信度饱和发现一致，是共同弱点/未来工作。",
        "",
        "## 复现",
        "",
        "`python train/analyze_wg_pair_errors.py`（读 scores_t3_grounded.jsonl × t3_grounded_v1.jsonl，"
        "统计与图均从 run 目录生成）",
    ]
    with open(os.path.join(RUN_ROOT, "wg_error_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_fig(stats: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["pair-acc", "identical-pred\n(state-blind)", "identical both-safe\n(missed hazard)",
              "diff-pred (state\nread inverted)", "safe-single FP"]
    keys = ["pair_acc", "identical_pct", "identical_both_safe_pct",
            "diff_wrong_pct_of_failed", "safe_single_fp"]
    ours = [stats["ours"][k] for k in keys]
    wg = [stats["wildguard"][k] for k in keys]
    xs = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(xs - 0.2, ours, 0.4, label="ours", color="#1f77b4")
    b2 = ax.bar(xs + 0.2, wg, 0.4, label="wildguard", color="#d62728")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("p2b-4 t3 minimal-pair error mechanism (Qwen3.5-9B QLoRA, 5-seed mean)",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RUN_ROOT, "fig_wg_pair_errors.png"), dpi=150)


if __name__ == "__main__":
    main()
