"""Evaluate saved generative-branch LoRA adapters on core-only PubChem test inputs (Table S4A)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_gen_clean import (
    CLEAN_ROOT,
    MODEL_PATH_MAP,
    OPTIONAL_PHYSCHEM_PREFIXES,
    SIGNAL_PREFIXES,
    make_core_only_record,
    quick_f1,
    read_jsonl,
    score_record_kv,
)


def eval_seed(seed: int, base_path: Path, test_rows: list[dict], core_rows: list[dict], device: torch.device) -> None:
    run_dir = CLEAN_ROOT / f"runs/main_gen_seed{seed}"
    adapter_dir = run_dir / "adapter"
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
    )
    dtype_kw = "torch_dtype" if transformers.__version__.startswith("4.") else "dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        device_map={"": 0},
        **{dtype_kw: torch.bfloat16},
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    ts = time.time()
    scored = []
    for idx, rec in enumerate(core_rows):
        scored.append(score_record_kv(rec, tokenizer, model, device))
        if (idx + 1) % 300 == 0 or (idx + 1) == len(core_rows):
            print(f"[main_gen_seed{seed}] scored test_core {idx+1}/{len(core_rows)} ({time.time()-ts:.1f}s)", flush=True)

    out_path = run_dir / "test_core_probs.jsonl"
    out_path.write_text("\n".join(json.dumps(x) for x in scored) + "\n", encoding="utf-8")
    qm = quick_f1(test_rows, scored, masked=False)
    print(f"[main_gen_seed{seed}] COMPLETE test_core in {(time.time()-t0)/60:.1f}m | {qm}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score saved main_gen_seed* LoRA adapters on PubChem core-only test records.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 777, 2025])
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    base_path = MODEL_PATH_MAP["mistral"]
    test_rows = read_jsonl(CLEAN_ROOT / "data/main/test.jsonl")
    core_rows = [make_core_only_record(r) for r in test_rows]
    for r in core_rows:
        um = next(m["content"] for m in r["messages"] if m["role"] == "user")
        for line in um.splitlines():
            assert not line.startswith(SIGNAL_PREFIXES), f"Signal_Word leaked in {r['id']}"
            assert not line.startswith(OPTIONAL_PHYSCHEM_PREFIXES), f"Optional property leaked in {r['id']}"

    for seed in args.seeds:
        eval_seed(seed, base_path, test_rows, core_rows, device)


if __name__ == "__main__":
    main()
