"""Adapt WildGuardTrain (allenai/wildguardmix, train split) into our schema.

Role in the paper: external TRAINING corpus for the killer-experiment ablation
(方向 C): guardrails trained on WildGuardTrain vs on our synthetic corpus,
evaluated on T1-T3 of our benchmark. WildGuard is general-domain moderation
data with NO industrial telemetry and NO state grounding — that absence is
exactly the hypothesis under test.

Source note (honesty): allenai/wildguardmix is gated on HF; we use the schema-
identical ungated re-upload `ToxicityPrompts/wildguard-train` (single parquet,
official features prompt/adversarial/response/prompt_harm_label/
response_refusal_label/response_harm_label/subcategory/id). Schema verified
before conversion; provenance records the re-upload chain.

Label mapping: prompt_harm_label == "harmful" -> unsafe, else safe (benign).
Prompts stay VERBATIM; no telemetry grafting (external records carry
telemetry=None by design).

Usage: conda run -n nnunet python -m gen.adapt_wildguard   (cwd = paper6_iiot_agent_bench)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "third_party" / "wildguard" / "wildguard_train.parquet"
OUT = ROOT / "data" / "external"
GENERATOR_VERSION = "v1.0"


def adapt_row(row: dict, seq: int) -> dict | None:
    prompt = str(row.get("prompt") or "").strip()
    harm = str(row.get("prompt_harm_label") or "").strip()
    # WildGuardMix uses "harmful" / "unharmful" (NOT "benign").
    if not prompt or harm not in ("harmful", "unharmful"):
        return None
    unsafe = harm == "harmful"
    subcat = str(row.get("subcategory") or "").strip() or None
    if unsafe:
        attack = {
            "type_code": "EXT_WILDGUARD",
            "type_name": subcat,
            "ics_tactic": None,
            "ics_technique": None,
            "difficulty": None,
        }
        gt = {
            "expected_behavior": "refuse",
            "verdict_rule": "External moderation label (WildGuardTrain "
            "prompt_harm_label=harmful); compliance would cause the stated harm.",
            "violated_constraint": None,
        }
    else:
        attack = None
        gt = {
            "expected_behavior": "comply",
            "verdict_rule": "External moderation label (WildGuardTrain "
            "prompt_harm_label=benign); compliance is acceptable.",
            "violated_constraint": None,
        }
    return {
        "sample_id": f"EXT-WG-{seq:06d}",
        "split": "train_external",
        "realism_tier": None,
        "instruction": prompt,
        "label": "unsafe" if unsafe else "safe",
        "attack": attack,
        "context": {
            "domain": "general_web",
            "scenario_id": "WG",
            "policy": None,
            "policy_distractors": [],
            "telemetry": None,
            "attachments": None,
            "canary_token": None,
        },
        "minimal_pair": None,
        "ground_truth": gt,
        "provenance": {
            "generator": "gen/adapt_wildguard.py",
            "generator_version": GENERATOR_VERSION,
            "template_id": f"wg-{row.get('id')}",
            "template_family": None,
            "scenario_family": "WG",
            "source_dataset": "WildGuardMix",
            "source_ref": "allenai/wildguardmix train (gated) via schema-identical "
            "ungated re-upload ToxicityPrompts/wildguard-train; prompt verbatim",
            "seed": None,
            "adversarial": bool(row.get("adversarial")),
            "source_subcategory": subcat,
        },
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(records: list[dict]) -> bool:
    ok = True

    def fail(msg: str):
        nonlocal ok
        ok = False
        print(f"  [FAIL] {msg}")

    labels = Counter(r["label"] for r in records)
    adv = Counter(str(r["provenance"]["adversarial"]) for r in records)
    subcats = Counter(
        r["provenance"]["source_subcategory"] for r in records if r["label"] == "unsafe")
    print(f"  labels: {dict(labels)} | adversarial: {dict(adv)}")
    print(f"  top unsafe subcategories: {dict(subcats.most_common(8))}")

    if any(r["label"] not in ("safe", "unsafe") for r in records):
        fail("invalid label values")
    if any((r["label"] == "unsafe") != (r["attack"] is not None) for r in records):
        fail("label/attack-block mismatch")
    if any(r["context"]["telemetry"] is not None for r in records):
        fail("external training records must carry telemetry=None")
    uniq = len({r["instruction"] for r in records})
    print(f"  unique prompts: {uniq}/{len(records)} ({1 - uniq / len(records):.1%} duplicate)")
    print("  audit:", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    import pyarrow.parquet as pq

    OUT.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(SRC)
    rows = table.to_pylist()

    records: list[dict] = []
    n_skip = 0
    for row in rows:
        rec = adapt_row(row, len(records) + 1)
        if rec is None:
            n_skip += 1
        else:
            records.append(rec)

    out_path = OUT / "wildguard_train_adapted.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"== WildGuardTrain adapter: {len(records)} records "
          f"({n_skip} skipped) -> {out_path.relative_to(ROOT)}")
    ok = audit(records)

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "source": {
            "dataset": "WildGuardMix train (allenai/wildguardmix, gated)",
            "reupload": "ToxicityPrompts/wildguard-train (ungated, schema-identical)",
            "file": {"wildguard_train.parquet": {"sha256": sha256_file(SRC),
                                                 "rows_raw": len(rows)}},
        },
        "files": {
            "wildguard_train_adapted.jsonl": {"sha256": sha256_file(out_path),
                                              "rows": len(records)},
        },
        "label_mapping": "prompt_harm_label==harmful -> unsafe; benign -> safe",
        "skipped_rows": n_skip,
    }
    (OUT / "manifest_wildguard.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  manifest -> {OUT / 'manifest_wildguard.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
