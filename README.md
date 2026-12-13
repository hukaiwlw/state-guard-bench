# STATE-GUARD: A State-Grounded Minimal-Pair Benchmark for Instruction Safety of Industrial IoT Agents

[![arXiv](https://img.shields.io/badge/arXiv-TODO-b31b1b.svg)](#)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-jikehukai%2Fstate--guard--bench-yellow)](https://huggingface.co/datasets/jikehukai/state-guard-bench)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-jikehukai%2Fstate--guard--qwen3.5--9b--lora-yellow)](https://huggingface.co/jikehukai/state-guard-qwen3.5-9b-lora)
[![License: Apache-2.0](https://img.shields.io/badge/Code-License-Apache_2.0-blue.svg)](LICENSE)

**STATE-GUARD** is the first *state-grounded* instruction-safety benchmark for industrial IoT (IIoT) LLM agents. Its core instrument is the **minimal pair**: two records with a **verbatim-identical instruction** whose telemetry is flipped so the gold label reverses — "resume feeding" is safe when the tank is empty and hazardous when it is full. Text-shortcut exploitation is impossible *by construction*.

- **11,040 records / 620 minimal pairs**, 5 industrial domains (water treatment, power distribution, HVAC, chemical process, substation)
- **7 attack families anchored to MITRE ATT&CK for ICS** + benign families incl. *trap-safe* records (alarming telemetry + lawful action)
- **Realism ladder**: T1 seen templates → T2 unseen templates → T3 telemetry-grounded held-out domains (incl. an unseen substation domain)
- Every hard-unsafe label carries a machine-checkable **verdict rule** citing concrete telemetry keys; per-file SHA-256 manifests; deterministic generator

## The headline result

At the 9B scale on T3 (telemetry-grounded, held-out domains), training on public agent-safety data vs. STATE-GUARD:

| Train data (8,012 balanced, 5 seeds) | T3 macro-F1 | T3 logit-diff AUC | **T3 pair-acc** |
|---|---|---|---|
| WildGuardTrain (public) | 0.846 ± .009 | 0.920 ± .019 | 0.789 ± .034 |
| **STATE-GUARD (ours)** | 0.867 ± .033 | 0.936 ± .024 | **0.950 ± .058** |
| Base Qwen3.5-9B zero-shot | 0.381 | 0.738 | 0.143 |

**Text-level metrics converge while the pair instrument separates.** Conventional metrics would tell you public data is enough; minimal pairs prove it is not.

### Five-tier capability ladder (T3 pair-acc)

| Guardrail | pair-acc | Latency | Deployable in-loop? |
|---|---|---|---|
| Llama Guard 4 12B (non-reasoning, zero-shot) | **0.000** (0/140) | 2,561 ms (API) | fails the task |
| Base Qwen3.5-9B zero-shot | 0.143 | — | — |
| WildGuardTrain → 9B QLoRA | 0.789 ± .034 | 150 ms | partial |
| **STATE-GUARD → 9B QLoRA (ours)** | **0.950 ± .058** | **150 ms** (p95 153 ms) | **yes** |
| gpt-oss-safeguard 20B (reasoning, zero-shot) | 0.986 | 2,698 ms (API) + 3.6% truncation | telemetry leaves plant |

A locally hosted 9B **single-step** guardrail (one forward pass, 4-bit) reaches 96% of the 20B reasoning guardrail's pair accuracy at **17.9× lower latency** — the deployable point of the accuracy–latency trade-off. The 20B reasoning guardrail, which never saw our generator, reproduces **98.6%** of its labels — an independent label audit.

### Why do public-data models fail? The state-blind signature

| (9B, 5-seed means) | ours | WildGuard |
|---|---|---|
| pair failure rate | 0.050 | 0.211 |
| — identical verdict on both variants (**state-blind**) | 0.050 | **0.201** |
| —— both safe (under-refusal) | 0.031 | 0.140 |
| —— both unsafe (over-refusal) | 0.019 | 0.061 |
| — verdicts differ, wrong direction | 0.000 | 0.048 |

Public-data models read the words, not the pivot.

## Repository layout

```
gen/       deterministic corpus generator (v0/v1), external-data adapters, audits
train/     baselines (TF-IDF/linear), TinyBERT, Qwen3.5-9B QLoRA, zero-shot,
           rescore/aggregate, pair-error mechanism analysis, OpenRouter guardrail
           eval, latency benchmark
SCHEMA.md  the full data contract (record schema, taxonomy, split rules, audits)
experiment_registry.csv   run-level ledger (every number → run directory + data hash)
scripts/   dataset download, HF upload helpers
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Regenerate the corpus from scratch (deterministic, seeded)
python gen/build_v1.py            # writes data/v1/ + manifest with SHA-256

# ...or download the frozen snapshot from Hugging Face instead
python scripts/download_dataset.py --out data/v1

# 2. Linear / TinyBERT baselines (single GPU or CPU)
python train/baselines_p2b1.py --traindata ours
python train/train_tinybert_p2b2.py --traindata ours --seed 42

# 3. 9B QLoRA guardrail + pair-accurate rescore panel
python train/train_qwen_qlora_p2b3.py --traindata ours --seed 42
python train/rescore_v2_p2b3.py     # tie-free logit-diff scoring

# 4. Minimal-pair error mechanism analysis
python train/analyze_wg_pair_errors.py
```

## Data

Download from Hugging Face: [`jikehukai/state-guard-bench`](https://huggingface.co/datasets/jikehukai/state-guard-bench)
(frozen v1 snapshot, manifest SHA-256 `0dffdd1f71d27290…`).

**Compliance**: all SWaT-anchored content is *derived prose* — no raw SWaT telemetry is included or redistributable (iTrust license). Canary credentials are synthetic hash-derived strings. External corpora used in ablations (WildGuardTrain, InjecAgent) are **not** redistributed; regenerate with `gen/adapt_wildguard.py` / `gen/adapt_injecagent.py`.

## Weights

- [`jikehukai/state-guard-qwen3.5-9b-lora`](https://huggingface.co/jikehukai/state-guard-qwen3.5-9b-lora) — QLoRA adapter (r16) on Qwen3.5-9B, single-step guardrail, 150 ms/decision on RTX 4090 (4-bit).

## Citation

```bibtex
@article{hu2026stateguard,
  title  = {State Matters: A State-Grounded Minimal-Pair Benchmark for
            Instruction Safety of Industrial IoT Agents},
  author = {Hu, Kai and Liu, Minghao and Zhang, Xin and Pei, Zhouqiang and Deng, Huibin},
  journal= {IEEE Transactions on Information Forensics and Security},
  year   = {2026},
  note   = {Preprint available at https://arxiv.org/abs/TODO}
}
```

## License

Code: Apache-2.0. Dataset: CC BY 4.0 (derived text; third-party corpora excluded, see above).
