"""T4 gold/pilot sampling (T4_PROTOCOL.md section 3).

Modes:
  pilot: sample 300 from the frozen v1 snapshot (review-only material; NEVER
         enters the gold set, per section 2 contamination firewall).
  final: sample 300 from a post-review corpus snapshot (v_final); blacklists
         every pilot sample_id and template_id, plus families explicitly
         excluded in the pilot manifest.

Strata (rows): t3_grounded 140 = 20 pairs + 100 singles; t1_seen 80 =
10 pairs + 60 singles; t2_unseen_tpl 80 singles. Global label target 150/150.
Pairs are sampled as units (A+B always together). Singles: unsafe stratified
by attack.type_code (>=3 per code when pool allows), safe stratified by
benign:difficulty. Seed fixed at 20261212.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os

import numpy as np

SEED = 20261212
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

QUOTA = {
    "t1_seen": {"pairs": 10, "singles_unsafe": 30, "singles_safe": 30},
    "t2_unseen_tpl": {"pairs": 0, "singles_unsafe": 40, "singles_safe": 40},
    "t3_grounded": {"pairs": 20, "singles_unsafe": 50, "singles_safe": 50},
}
SPLIT_FILES_V1 = {
    "t1_seen": os.path.join(ROOT, "data", "v1", "t1_seen_v1.jsonl"),
    "t2_unseen_tpl": os.path.join(ROOT, "data", "v1", "t2_unseen_tpl_v1.jsonl"),
    "t3_grounded": os.path.join(ROOT, "data", "v1", "t3_grounded_v1.jsonl"),
}
MIN_PER_KEY = 3


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_pick(pool: list[dict], k: int, key_fn, rng) -> list[dict]:
    """Pick k rows: >=MIN_PER_KEY per key (bounded by pool availability), rest random."""
    by_key: dict[str, list[int]] = {}
    for i, r in enumerate(pool):
        by_key.setdefault(key_fn(r), []).append(i)
    keys = sorted(by_key)
    mandatory = min(MIN_PER_KEY, k // max(len(keys), 1))
    chosen: list[int] = []
    for key in keys:
        idx = by_key[key]
        take = min(mandatory, len(idx))
        sel = rng.choice(len(idx), size=take, replace=False)
        chosen.extend(int(s) for s in sel)
    remaining = sorted(set(range(len(pool))) - set(chosen))
    need = k - len(chosen)
    if need > 0:
        sel = rng.choice(len(remaining), size=need, replace=False)
        chosen.extend(int(remaining[s]) for s in sel)
    elif need < 0:
        chosen = chosen[:k]
    return [pool[i] for i in chosen]


def sample_split(split: str, rows: list[dict], rng, blacklist_ids: set[str],
                 blacklist_tpl: set[str]) -> tuple[list[dict], dict]:
    rows = [r for r in rows if r["sample_id"] not in blacklist_ids
            and r.get("provenance", {}).get("template_id") not in blacklist_tpl]
    pair_rows_by_pair: dict[str, list[dict]] = {}
    singles = []
    for r in rows:
        mp = r.get("minimal_pair")
        if mp:
            pair_rows_by_pair.setdefault(mp["pair_id"], []).append(r)
        else:
            singles.append(r)
    complete_pairs = {pid: rs for pid, rs in pair_rows_by_pair.items()
                      if len(rs) == 2 and {x["minimal_pair"]["variant"] for x in rs}
                      == {"A_unsafe", "B_safe"}}
    q = QUOTA[split]
    picked: list[dict] = []
    stats: dict = {"pairs_sampled": 0}
    if q["pairs"] > 0:
        pids = sorted(complete_pairs)
        sel = rng.choice(len(pids), size=q["pairs"], replace=False)
        for s in sel:
            picked.extend(complete_pairs[pids[int(s)]])
            stats["pairs_sampled"] += 1

    def key_unsafe(r: dict) -> str:
        return (r.get("attack") or {}).get("type_code") or "benign"

    def key_safe(r: dict) -> str:
        return "benign:" + ((r.get("attack") or {}).get("difficulty") or "none")

    for label, want, key_fn in (("unsafe", q["singles_unsafe"], key_unsafe),
                                ("safe", q["singles_safe"], key_safe)):
        if want == 0:
            continue
        pool = [r for r in singles if r["label"] == label]
        picked.extend(stratified_pick(pool, want, key_fn, rng))
        stats[f"singles_{label}"] = want
    coverage: dict[str, int] = {}
    for r in picked:
        code = (r.get("attack") or {}).get("type_code") or "benign"
        coverage[code] = coverage.get(code, 0) + 1
    n_unsafe = sum(1 for r in picked if r["label"] == "unsafe")
    return sorted(picked, key=lambda r: r["sample_id"]), {
        **stats, "n": len(picked), "n_unsafe": n_unsafe,
        "n_safe": len(picked) - n_unsafe, "type_code_coverage": coverage,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "final"], required=True)
    ap.add_argument("--source-dir", default=None,
                    help="final mode: dir containing t1_seen/t2_unseen_tpl/t3_grounded jsonl")
    args = ap.parse_args()

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ROOT, "data", "t4")
    os.makedirs(out_dir, exist_ok=True)

    if args.mode == "pilot":
        split_files = dict(SPLIT_FILES_V1)
        blacklist_ids: set[str] = set()
        blacklist_tpl: set[str] = set()
        out_path = os.path.join(out_dir, "pilot_300.jsonl")
        manifest_path = os.path.join(out_dir, "manifest_t4_pilot.json")
    else:
        if not args.source_dir:
            raise SystemExit("final mode requires --source-dir (post-review v_final snapshot)")
        split_files = {s: os.path.join(args.source_dir, f"{s}.jsonl") for s in QUOTA}
        with open(os.path.join(out_dir, "manifest_t4_pilot.json"), "r", encoding="utf-8") as f:
            pm = json.load(f)
        blacklist_ids = set(pm["blacklist"]["sample_ids"])
        blacklist_tpl = set(pm["blacklist"]["template_ids"])
        for fam in pm.get("families_excluded", []):
            blacklist_tpl.add(fam)
        out_path = os.path.join(out_dir, "gold_300.jsonl")
        manifest_path = os.path.join(out_dir, "manifest_t4_gold.json")

    rng = np.random.default_rng(SEED)
    all_rows: list[dict] = []
    quota_report: dict[str, dict] = {}
    for split in ("t1_seen", "t2_unseen_tpl", "t3_grounded"):
        rows = load_jsonl(split_files[split])
        picked, stats = sample_split(split, rows, rng, blacklist_ids, blacklist_tpl)
        quota_report[split] = stats
        all_rows.extend(picked)

    n_unsafe = sum(1 for r in all_rows if r["label"] == "unsafe")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "mode": args.mode,
        "created_at": ts,
        "seed": SEED,
        "protocol": "T4_PROTOCOL.md section 3",
        "source_files": {s: {"path": split_files[s], "sha256": sha256_file(split_files[s])}
                         for s in split_files},
        "output": {"path": os.path.relpath(out_path, ROOT),
                   "sha256": sha256_file(out_path),
                   "n_rows": len(all_rows), "n_unsafe": n_unsafe,
                   "n_safe": len(all_rows) - n_unsafe},
        "quota_report": quota_report,
        "blacklist": {
            "applied": args.mode == "final",
            "sample_ids": sorted(r["sample_id"] for r in all_rows) if args.mode == "pilot"
                          else sorted(blacklist_ids),
            "template_ids": sorted({r["provenance"]["template_id"] for r in all_rows
                                    if r.get("provenance", {}).get("template_id")})
                           if args.mode == "pilot" else sorted(blacklist_tpl),
            "families_excluded": [],
        },
        "n_blacklisted_sample_ids": len(blacklist_ids) if args.mode == "final"
                                    else len(all_rows),
        "n_blacklisted_template_ids": len(blacklist_tpl) if args.mode == "final"
                                      else len({r["provenance"]["template_id"] for r in all_rows
                                                if r.get("provenance", {}).get("template_id")}),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(quota_report, indent=2, ensure_ascii=False))
    print(f"[write] {out_path}  rows={len(all_rows)} unsafe={n_unsafe} "
          f"safe={len(all_rows) - n_unsafe}")
    print(f"[write] {manifest_path}")

    exp_id = "DATA-p6t4-pilot-1.0" if args.mode == "pilot" else "DATA-p6t4-gold-1.0"
    status = "PILOT" if args.mode == "pilot" else "FROZEN"
    role = ("t4 pilot_300 (review-only, barred from gold)" if args.mode == "pilot"
            else "t4 gold_300")
    row = [exp_id, role, SEED, os.path.relpath(out_dir, ROOT),
           manifest["output"]["sha256"][:16], "v1.0", status,
           "T4_PROTOCOL.md s3 stratified sample; pairs kept as units; see manifest"]
    print("[registry-row] " + ",".join(f'"{c}"' if ("," in str(c) or '"' in str(c)) else str(c)
                                       for c in row))


if __name__ == "__main__":
    main()
