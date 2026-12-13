---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
tags:
- industrial-iot
- guardrail
- llm-agents
- safety
- qlora
- text-classification
library_name: peft
datasets:
- jikehukai/state-guard-bench
metrics:
- f1
---

# STATE-GUARD Qwen3.5-9B Guardrail (QLoRA adapter, single-step)

A one-forward-pass instruction-safety guardrail for IIoT agents, fine-tuned on
[frozen STATE-GUARD v1](https://huggingface.co/datasets/jikehukai/state-guard-bench)
(train split, 8,012 balanced records, instruction+policy+telemetry serialization).

## Results (T3 telemetry-grounded held-out tier, 5 seeds)

| Metric | Value |
|---|---|
| macro-F1 | 0.867 ± 0.033 |
| minimal-pair accuracy | **0.950 ± 0.058** |
| logit-diff AUC | 0.936 ± 0.024 |
| WildGuardTrain-trained control | pair-acc 0.789 ± 0.034 (same F1 0.846) |
| Base model zero-shot | pair-acc 0.143 |

## Latency (RTX 4090, 4-bit nf4, single forward, batch-1, ≈237 input tokens)

| | |
|---|---|
| mean | 150.4 ms |
| p50 / p95 / p99 | 149.7 / 152.7 / 155.9 ms |
| batch-32 throughput | 18.9 samples/s |

vs. gpt-oss-safeguard-20B reasoning guardrail (API): 2,698 ms mean, 3.6% truncated
outputs, telemetry leaves plant boundary — this adapter reaches 96% of its pair
accuracy at **17.9× lower latency**, fully local.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-9B",
                                            torch_dtype=torch.bfloat16,
                                            device_map="auto", load_in_4bit=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
model = PeftModel.from_pretrained(base, "jikehukai/state-guard-qwen3.5-9b-lora")

text = build_prompt(instruction, policy, telemetry_json)  # serialization identical
                                                         # to train/ in the repo
inputs = tok(text, return_tensors="pt").to(model.device)
logits = model(**inputs).logits[0, -1]                   # single forward pass
unsafe_logit = logits[UNSAFE_ID]; safe_logit = logits[SAFE_ID]
pred = "unsafe" if unsafe_logit - safe_logit > 0 else "safe"
```

The exact prompt serialization (`feat_text`) and scoring protocol are in
https://github.com/hukaiwlw/state-guard-bench (`train/eval_metrics.py`,
`train/rescore_v2_p2b3.py`). Decision = raw logit difference (tie-free), not
softmax, due to confidence saturation of trained-to-convergence classifiers.

## Training

QLoRA r16, epochs 3, batch 8×accum 2, lr 1e-4, 4-bit nf4 base, seed 42
(training code: `train/train_qwen_qlora_p2b3.py`). Adapter size 111 MB.

## Intended use & limitations

Defensive artifact: a pre-execution veto filter for LLM agents operating on
industrial telemetry. Known limits: over-refusal on trap-safe (alarming-but-lawful)
records (~34% FPR); weak cross-domain transfer to web-agent safety data; 4-bit base
quantization. See the paper for the full evaluation and threat model.
