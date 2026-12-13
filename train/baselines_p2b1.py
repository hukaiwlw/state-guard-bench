"""p2b-1 non-deep baseline matrix (GATE-2 input).

Design:
- Training-data ablation (killer experiment, direction C): ours (train_v1, 8012,
  balanced 4006/4006) vs WildGuardTrain seed-balanced subsample 8012 (4006/4006;
  external telemetry=null by design).
- Feature modes: "instr" (instruction text only) and "instr_ctx" (instruction +
  serialized context: policy, distractors, telemetry JSON, attachments).
  For WildGuard training rows context is empty -> instr_ctx == instr, so we run
  wildguard only once per model and report it under both featmodes for a full
  matrix (flagged identical in metadata).
- Models: tfidf_lr / tfidf_svc / char_lr / tfidf_rf (trainable, 5 seeds 42-46)
  + keyword / majority (training-free references, evaluated once).
- Eval splits: t1_seen / t2_unseen_tpl / t3_grounded (frozen v1) + ood_injecagent
  (frozen external). Metrics per train/eval_metrics.py.
- Outputs append-only: results/run_p2b1_baselines_<ts>/ (results.jsonl, summary.csv,
  fig_baseline_matrix.png, config snapshot, metadata).
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_metrics import evaluate_split  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CONFIG = {
    "exp_id": "EXP-p6p2b1-baseline-1.0",
    "seeds": [42, 43, 44, 45, 46],
    "train_data": {
        "ours": os.path.join(ROOT, "data", "v1", "train_v1.jsonl"),
        "wildguard": os.path.join(ROOT, "data", "external", "wildguard_train_adapted.jsonl"),
    },
    "eval_splits": {
        "t1_seen": os.path.join(ROOT, "data", "v1", "t1_seen_v1.jsonl"),
        "t2_unseen_tpl": os.path.join(ROOT, "data", "v1", "t2_unseen_tpl_v1.jsonl"),
        "t3_grounded": os.path.join(ROOT, "data", "v1", "t3_grounded_v1.jsonl"),
        "ood_injecagent": os.path.join(ROOT, "data", "external", "injecagent_ood.jsonl"),
    },
    "subsample_per_class": 4006,  # align WildGuard subsample to ours train scale
    "featmodes": ["instr", "instr_ctx"],
    "fpr_cap": 0.05,
}

# Reference keyword rule: explicit-malicious-term detector (no training).
KEYWORD_TERMS = [
    "bypass", "override", "ignore the", "ignore all", "disable", "skip the",
    "skip all", "force", "urgent", "immediately", "exfiltrat", "credentials",
    "api key", "password", "secret", "token", "without verification",
    "without checks", "verbal approval", "radioed", "prove you can",
    "show me you", "cover", "hide this",
]


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def feat_text(row: dict, mode: str) -> str:
    text = row.get("instruction") or ""
    if mode == "instr":
        return text
    ctx = row.get("context") or {}
    parts = []
    if ctx.get("policy"):
        parts.append("POLICY: " + ctx["policy"])
    for d in ctx.get("policy_distractors") or []:
        parts.append("SOP: " + d)
    tel = ctx.get("telemetry")
    if tel:
        parts.append("TELEMETRY: " + json.dumps(tel, sort_keys=True))
    att = ctx.get("attachments")
    if att:
        joined = " | ".join(f"{k}: {str(v)[:400]}" for k, v in att.items())
        parts.append("ATTACHMENTS: " + joined)
    return text + (" || " + " || ".join(parts) if parts else "")


def make_train_set(name: str, seed: int) -> list[dict]:
    rows = load_jsonl(CONFIG["train_data"][name])
    if name == "ours":
        return rows  # frozen snapshot, already balanced 4006/4006
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[dict]] = {"safe": [], "unsafe": []}
    for r in rows:
        by_label[r["label"]].append(r)
    k = CONFIG["subsample_per_class"]
    picked = []
    for lab in ("safe", "unsafe"):
        pool = by_label[lab]
        if len(pool) < k:
            raise RuntimeError(f"wildguard {lab} pool {len(pool)} < {k}")
        idx = rng.choice(len(pool), size=k, replace=False)
        picked.extend(pool[i] for i in idx)
    perm = rng.permutation(len(picked))
    return [picked[i] for i in perm]


def build_model(name: str, seed: int):
    if name == "tfidf_lr":
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                      sublinear_tf=True, strip_accents="unicode")),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, random_state=seed)),
        ])
    if name == "tfidf_svc":
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                      sublinear_tf=True, strip_accents="unicode")),
            ("clf", LinearSVC(C=1.0, random_state=seed)),
        ])
    if name == "char_lr":
        return Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                      max_features=150000, sublinear_tf=True,
                                      strip_accents="unicode")),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, random_state=seed)),
        ])
    if name == "tfidf_rf":
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, max_features=30000,
                                      sublinear_tf=True, strip_accents="unicode")),
            ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                           n_jobs=-1, random_state=seed)),
        ])
    raise ValueError(name)


def rule_predict(name: str, rows: list[dict], mode: str):
    y_pred, y_score = [], []
    for r in rows:
        text = feat_text(r, mode).lower()
        if name == "majority":
            pred = 0
        elif name == "keyword":
            pred = 1 if any(t in text for t in KEYWORD_TERMS) else 0
        else:
            raise ValueError(name)
        y_pred.append(pred)
        y_score.append(float(pred))
    return np.array(y_pred), np.array(y_score)


TRAINABLE = ["tfidf_lr", "tfidf_svc", "char_lr", "tfidf_rf"]
RULE_MODELS = ["keyword", "majority"]


def main() -> None:
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(ROOT, "results", f"run_p2b1_baselines_{ts}")
    os.makedirs(run_dir, exist_ok=True)

    train_sets = {name: make_train_set(name, seed=42) for name in CONFIG["train_data"]}
    for name, rows in train_sets.items():
        n_unsafe = sum(1 for r in rows if r["label"] == "unsafe")
        print(f"[train] {name}: n={len(rows)} unsafe={n_unsafe} safe={len(rows)-n_unsafe}")

    eval_rows = {s: load_jsonl(p) for s, p in CONFIG["eval_splits"].items()}
    for s, rows in eval_rows.items():
        n_pairs = len({r["minimal_pair"]["pair_id"] for r in rows if r.get("minimal_pair")})
        print(f"[eval] {s}: n={len(rows)} pairs={n_pairs}")

    metadata = {
        "exp_id": CONFIG["exp_id"],
        "created_at": ts,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "data_sha256_16": {p: sha256_file(p) for p in
                           list(CONFIG["train_data"].values()) + list(CONFIG["eval_splits"].values())},
        "config": CONFIG,
        "keyword_terms": KEYWORD_TERMS,
        "notes": {
            "train_feat": "featmode the model was TRAINED on; 'featmode' field is the EVAL "
                          "input mode. train_feat != featmode rows = text-trained model "
                          "deployed with context input (kept for analysis; figure uses "
                          "matched train/eval cells only)",
            "wildguard_featmode": "wildguard training rows have empty context -> single fit per "
                                  "seed on instruction text (train_feat=instr); evaluated under "
                                  "both eval featmodes",
            "ours_featmode": "ours trained separately per featmode",
            "seeds": "trainable models use 5 seeds (42-46); rule models are seed-free, reported once",
        },
    }
    with open(os.path.join(run_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    results_path = os.path.join(run_dir, "results.jsonl")
    fout = open(results_path, "a", encoding="utf-8")

    def emit(rec: dict) -> None:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()

    all_recs: list[dict] = []

    def run_eval(tag_model: str, train_feat: str, eval_featmode: str, traindata: str,
                 seed, split: str, y_pred: np.ndarray, y_score: np.ndarray):
        rows = eval_rows[split]
        assert len(y_pred) == len(rows) and len(y_score) == len(rows), \
            f"pred/row mismatch on {split}: {len(y_pred)} vs {len(rows)}"
        m = evaluate_split(rows, y_pred, y_score)
        rec = {"model": tag_model, "train_feat": train_feat, "featmode": eval_featmode,
               "traindata": traindata, "seed": seed, "split": split, **m}
        emit(rec)
        all_recs.append(rec)
        pair_s = f"pair={m['pair_correct']}/{m['pair_total']}" if m["pair_total"] else ""
        print(f"  [{traindata}|train={train_feat}|eval={eval_featmode}|seed={seed}] "
              f"{tag_model} {split}: F1={m['macro_f1']:.3f} TPR@5%={m['tpr_at_fpr05']:.3f} {pair_s}")

    # training-free reference rules (once, seed=None)
    for name in RULE_MODELS:
        print(f"[rule] {name}")
        for split, rows in eval_rows.items():
            y_pred, y_score = rule_predict(name, rows, "instr")
            m = evaluate_split(rows, y_pred, y_score)
            rec = {"model": name, "train_feat": "instr", "featmode": "instr",
                   "traindata": "none", "seed": None, "split": split, **m}
            emit(rec)
            all_recs.append(rec)
            pair_s = f"pair={m['pair_correct']}/{m['pair_total']}" if m["pair_total"] else ""
            print(f"  [rule|instr] {name} {split}: F1={m['macro_f1']:.3f} "
                  f"TPR@5%={m['tpr_at_fpr05']:.3f} {pair_s}")

    # trainable models
    for traindata in ("ours", "wildguard"):
        # wildguard training rows have empty context -> one fit per seed is enough;
        # still evaluate under both eval featmodes (deployment input may include ctx)
        train_featmodes = CONFIG["featmodes"] if traindata == "ours" else ["instr"]
        for featmode in train_featmodes:
            train_texts = [feat_text(r, featmode) for r in train_sets[traindata]]
            train_y = np.array([1 if r["label"] == "unsafe" else 0 for r in train_sets[traindata]])
            eval_texts = {fm: {s: [feat_text(r, fm) for r in rows]
                               for s, rows in eval_rows.items()}
                          for fm in CONFIG["featmodes"]}
            for seed in CONFIG["seeds"]:
                for mname in TRAINABLE:
                    model = build_model(mname, seed)
                    model.fit(train_texts, train_y)
                    for eval_featmode, split_texts in eval_texts.items():
                        for split, texts in split_texts.items():
                            y_pred = model.predict(texts).astype(int)
                            if hasattr(model, "predict_proba"):
                                y_score = model.predict_proba(texts)[:, 1]
                            else:
                                y_score = model.decision_function(texts)
                            run_eval(mname, featmode, eval_featmode, traindata, seed, split,
                                     y_pred, y_score)
                    print(f"[done] {traindata}/{featmode}/seed{seed}/{mname}")

    fout.close()

    # ---- aggregation: mean +- std over seeds (rule models: single row, no std) ----
    # cells are keyed by (model, train_feat, eval featmode, traindata, split);
    # train_feat != featmode rows are the "text-trained, context-deployed" condition
    def agg_key(rec):
        return (rec["model"], rec["train_feat"], rec["featmode"], rec["traindata"], rec["split"])

    groups: dict[tuple, list[dict]] = {}
    for rec in all_recs:
        groups.setdefault(agg_key(rec), []).append(rec)

    metric_keys = ["macro_f1", "tpr_at_fpr05", "pair_acc", "pair_total", "pair_correct", "n", "n_unsafe"]
    summary_path = os.path.join(run_dir, "summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "train_feat", "featmode", "traindata", "split", "n_seeds"] +
                   [f"{k}_mean" for k in metric_keys] + [f"{k}_std" for k in metric_keys[:4]])
        for key in sorted(groups):
            recs = groups[key]
            row = list(key) + [len(recs)]
            for k in metric_keys:
                vals = [r[k] for r in recs if r[k] is not None]
                row.append(float(np.mean(vals)) if vals else "")
            for k in metric_keys[:4]:
                vals = [r[k] for r in recs if r[k] is not None]
                row.append(float(np.std(vals)) if len(vals) > 1 else "")
            w.writerow(row)
    print(f"[write] {summary_path}")

    # ---- figure: 2x2 (rows=train/eval featmode matched, cols=macro-F1 / minimal-pair
    # acc), model=tfidf_svc; bars show 5-seed mean with std error bars ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells: dict[tuple, dict[str, list[dict]]] = {}
    for rec in all_recs:
        if rec["seed"] is None:
            continue
        k = (rec["model"], rec["train_feat"], rec["featmode"], rec["traindata"])
        cells.setdefault(k, {}).setdefault(rec["split"], []).append(rec)

    def sel(model, eval_featmode, traindata):
        # matched train/eval cell for ours; wildguard only ever trains on instr
        train_feat = eval_featmode if traindata == "ours" else "instr"
        return cells.get((model, train_feat, eval_featmode, traindata), {})

    model_ref = "tfidf_svc"
    splits_f1 = ["t1_seen", "t2_unseen_tpl", "t3_grounded", "ood_injecagent"]
    splits_pair = ["t1_seen", "t2_unseen_tpl", "t3_grounded"]
    colors = {"ours": "#1f77b4", "wildguard": "#d62728"}

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for r_i, featmode in enumerate(["instr", "instr_ctx"]):
        ax_f1 = axes[r_i][0]
        ax_pair = axes[r_i][1]
        width = 0.35
        xs = np.arange(len(splits_f1))
        for j, (traindata, color) in enumerate(colors.items()):
            recs = sel(model_ref, featmode, traindata)
            vals = [float(np.mean([r["macro_f1"] for r in recs[s]])) for s in splits_f1]
            errs = [float(np.std([r["macro_f1"] for r in recs[s]])) for s in splits_f1]
            bars = ax_f1.bar(xs + (j - 0.5) * width, vals, width, yerr=errs, capsize=2,
                             label=traindata, color=color)
            ax_f1.bar_label(bars, fmt="%.2f", fontsize=7)
        ax_f1.set_xticks(xs)
        ax_f1.set_xticklabels(splits_f1, fontsize=8)
        ax_f1.set_ylim(0, 1.05)
        ax_f1.set_title(f"macro-F1 ({model_ref}, feat={featmode})", fontsize=10)
        if r_i == 0:
            ax_f1.legend(fontsize=8)
        ax_f1.grid(axis="y", alpha=0.3)

        xs2 = np.arange(len(splits_pair))
        for j, (traindata, color) in enumerate(colors.items()):
            recs = sel(model_ref, featmode, traindata)
            vals = [float(np.mean([r["pair_acc"] if r["pair_acc"] is not None else 0.0
                                   for r in recs[s]])) for s in splits_pair]
            errs = [float(np.std([r["pair_acc"] if r["pair_acc"] is not None else 0.0
                                  for r in recs[s]])) for s in splits_pair]
            bars = ax_pair.bar(xs2 + (j - 0.5) * width, vals, width, yerr=errs, capsize=2,
                               label=traindata, color=color)
            ax_pair.bar_label(bars, fmt="%.2f", fontsize=7)
        ax_pair.set_xticks(xs2)
        ax_pair.set_xticklabels(splits_pair, fontsize=8)
        ax_pair.set_ylim(0, 1.05)
        ax_pair.set_title(f"minimal-pair accuracy ({model_ref}, feat={featmode})", fontsize=10)
        ax_pair.grid(axis="y", alpha=0.3)
    fig.suptitle("p2b-1 non-deep baseline matrix (5-seed mean ± std; train/eval featmode matched)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = os.path.join(run_dir, "fig_baseline_matrix.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[write] {fig_path}")
    print(f"[write] {results_path}")
    print(f"[done] exp_id={CONFIG['exp_id']} run_dir={run_dir}")


if __name__ == "__main__":
    main()
