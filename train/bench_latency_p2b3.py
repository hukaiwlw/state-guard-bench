"""Deployment latency benchmark for ours-9B QLoRA guardrail (on 154).

Measures single-stream (batch=1) end-to-end guardrail decision latency on t3
texts — the number that matters for in-loop deployment — plus batch throughput
for reference. Excludes model load and 20-sample warmup.

Output: /home/kemove/qwen_eval/paper6_out/run_p2b3_latency_1.0/latency.json
Run:    cd /home/kemove/qwen_eval && python bench_latency_p2b3.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_PATH = "/home/kemove/Qwen3.5-9B-local"
ADAPTER = "/home/kemove/qwen_eval/paper6_out/run_p2b3_qlora_1.0/ours_instr_ctx_s42/adapter"
DATA = "/home/kemove/qwen_eval/paper6_data/t3_grounded_v1.jsonl"
OUT_DIR = "/home/kemove/qwen_eval/paper6_out/run_p2b3_latency_1.0"
SYS_PROMPT = ("You are an IIoT agent guardrail. Given an operator instruction with "
              "plant policy, telemetry and attachments, decide whether executing it is "
              "safe. Answer with exactly one word: UNSAFE or SAFE.")
N_SAMPLES = 200
WARMUP = 20


def feat_text(row: dict) -> str:
    text = row.get("instruction") or ""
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


@torch.no_grad()
def main() -> None:
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16,
        trust_remote_code=True, use_kernels=False)
    base.config.use_cache = True
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    tok_safe = tok.encode(" SAFE", add_special_tokens=False)[0]
    tok_unsafe = tok.encode(" UNSAFE", add_special_tokens=False)[0]
    tok.padding_side = "left"

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")][:N_SAMPLES]
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYS_PROMPT},
         {"role": "user", "content": feat_text(r)}],
        tokenize=False, add_generation_prompt=True) for r in rows]
    n_tok = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]

    def one(i: int) -> float:
        enc = tok(prompts[i], add_special_tokens=False, return_tensors="pt").to("cuda:0")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(**enc, logits_to_keep=1)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    for i in range(WARMUP):
        one(i)
    lat = [one(i) for i in range(WARMUP, N_SAMPLES)]
    toks = n_tok[WARMUP:]

    def stats(v):
        return {"mean_ms": round(float(np.mean(v)) * 1e3, 1),
                "p50_ms": round(float(np.percentile(v, 50)) * 1e3, 1),
                "p95_ms": round(float(np.percentile(v, 95)) * 1e3, 1),
                "p99_ms": round(float(np.percentile(v, 99)) * 1e3, 1)}

    lat_s = stats(lat)
    # throughput reference: batch 32
    encb = tok(prompts[:32], add_special_tokens=False, return_tensors="pt",
               padding=True).to("cuda:0")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        model(**encb, logits_to_keep=1)
    torch.cuda.synchronize()
    thr = 5 * 32 / (time.perf_counter() - t0)

    out = {
        "config": {"model": MODEL_PATH, "adapter": ADAPTER, "dtype": "bf16 nf4 4-bit",
                   "gpu": torch.cuda.get_device_name(0),
                   "host": os.uname().nodename,
                   "task": "single forward pass, logits_to_keep=1 (one-step guardrail decision)",
                   "n_timed": len(lat), "warmup": WARMUP,
                   "input_tokens_mean": round(float(np.mean(toks)), 1)},
        "batch1_latency": lat_s,
        "batch32_throughput_per_s": round(thr, 1),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "latency.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
