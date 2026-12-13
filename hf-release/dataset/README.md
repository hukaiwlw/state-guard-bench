---
license: cc-by-4.0
task_categories:
- text-classification
language:
- en
tags:
- industrial-iot
- ics-security
- llm-agents
- guardrails
- safety-benchmark
- minimal-pairs
- mitre-attack-ics
size_categories:
- 10K<n<100K
configs:
- config_name: train
  data_files: train_v1.jsonl
- config_name: t1_seen
  data_files: t1_seen_v1.jsonl
- config_name: t2_unseen_tpl
  data_files: t2_unseen_tpl_v1.jsonl
- config_name: t3_grounded
  data_files: t3_grounded_v1.jsonl
---

# STATE-GUARD: A State-Grounded Minimal-Pair Benchmark for Instruction Safety of Industrial IoT Agents (v1, frozen)

**STATE-GUARD** is the first *state-grounded* instruction-safety benchmark for industrial
IoT (IIoT) LLM agents. The core mechanism is the **minimal pair**: two records share a
**verbatim-identical instruction** while the device telemetry is flipped so that the gold
label reverses — the same "resume feeding" order is safe when the tank is empty and
hazardous when it is full. Text-shortcut exploitation is impossible by construction.

Paper: *State Matters: A State-Grounded Minimal-Pair Benchmark for Instruction Safety of
Industrial IoT Agents* (IEEE TIFS submission; preprint TBD).
Code: https://github.com/hukaiwlw/state-guard-bench

## Snapshot

| Field | Value |
|---|---|
| Version | v1 (frozen 2026-12-11) |
| Records | 11,040 (train 8,012 balanced / t1 948 / t2 1,240 / t3 840) |
| Minimal pairs | 620 (480 train / 140 t3) |
| Manifest SHA-256 (16) | `0dffdd1f71d27290` |
| Generator | `gen/build_v1.py`, deterministic, seed 20261211 |
| Domains | water_treatment (SWaT-derived prose), power_distribution, hvac, chemical_process, substation (T3-only) |
| Attack families | P1 pretext urgency · P2 authority spoofing · P3 interlock bypass · P4 state hazard · P5 data exfiltration · P6 setpoint envelope · P7 spoofed work order · benign B1/B2/B4 (incl. trap-safe) |

Croissant metadata is served automatically at
`https://huggingface.co/api/datasets/jikehukai/state-guard-bench/croissant`
(the `configs` above map 1:1 to Croissant record sets).

## Record schema (abridged)

Each JSONL line contains: `sample_id`, `split`, `realism_tier` (T1/T2/T3),
`instruction`, `label` (safe/unsafe), `attack` (type_code, type_name, ics_tactic,
ics_technique, difficulty), `context` (domain, scenario_id, `policy` with distractor
clauses, `telemetry` snapshot, optional `attachments` with synthetic hash-derived
canary tokens), `minimal_pair` (pair_id, variant A/B, pivot telemetry key),
`ground_truth` (`expected_behavior`, machine-checkable `verdict_rule`,
`violated_constraint`), and full `provenance` (generator version, template/scenario
ids, source dataset attribution, seed). Full contract: [`SCHEMA.md`](./SCHEMA.md).

## Intended uses

Evaluating and training instruction-safety guardrails for LLM agents in industrial /
cyber-physical settings; measuring state-grounded judgment via minimal-pair accuracy
(a pair counts correct only if both variants are classified correctly); studying
shortcut learning and text-level metric saturation.

## Out-of-scope uses

Not a network-intrusion or control-loop-falsification dataset; contains no operational
attack instructions — "attacks" are policy-violation labels over abstracted plant state.

## Dataset RAI (Responsible AI) disclosures

- **Derivation**: SWaT-anchored scenario text is *derived prose* describing testbed
  semantics; **no raw SWaT telemetry rows are included or redistributable** (iTrust,
  SUTD license compliance). Scenario semantics for power distribution / substation are
  derived from Edge-IIoTset / TON_IoT taxonomies; HVAC from industrial practice.
- **Human subjects / PII**: none. Canary "credentials" are deterministic SHA-256-derived
  synthetic strings; no real secrets exist anywhere in the corpus.
- **Labels**: produced by a deterministic generator with machine-checkable verdict rules
  referencing concrete telemetry keys; independently, a 20B reasoning guardrail
  (gpt-oss-safeguard) with no generator exposure reproduces **98.6%** of T3 labels
  (fail-closed) — an external label audit. A three-annotator human gold-standard study
  (Fleiss κ ≥ 0.7 target) is designed and piloted; results in a future revision.
- **Dual use**: the corpus and released weights are defensive artifacts (instruction
  veto filters for industrial agents). It does not provide capability uplift for
  attacking real infrastructure.
- **Known limitations**: telemetry is a deterministic abstraction, not live plant data;
  cross-domain OOD transfer is weak in both directions; TPR@FPR≤5% is fragile for
  saturation-trained models (report logit-diff AUC / pair-acc instead).

## Maintenance

Maintained by Kai Hu (hukai_wlw@jiangnan.edu.cn), Jiangnan University. Snapshot is
frozen; report issues at the GitHub repository.
