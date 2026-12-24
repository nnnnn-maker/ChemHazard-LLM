"""Clean zero-Pictograms Generative Branch (Gen) & Open-Source LLM Baseline trainer + fast KV-cache soft scorer.
Supports:
  --model {mistral, qwen, gemma, chatglm, chemllm}
  --split {main, scaffold}
  --seed {123, 777, 2025}
  --raw-train (uses train_raw9244.jsonl for Table 2 open-source LLM controls)
  --mask-signal 0.0|0.30 (for Fig. 3b signal-word masking control)
  --field-mode {full, extended_nosig, core_nosig} (for Fig. 3a signal-free Core vs Extended control)
  --zero-shot-only (skips training, runs zero-shot inference for Table 2)
"""
from __future__ import annotations

import os
import tempfile

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

IGNORE_INDEX = -100
KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
SORTED_KS = sorted(KS)
OPTIONAL_PHYSCHEM_PREFIXES = (
    "- BoilingPoint:", "- MeltingPoint:", "- FlashPoint:",
    "- VaporPressure:", "- Density:", "- WaterSolubility:", "- PhysicalState:",
)
SIGNAL_PREFIXES = ("- Signal_Word:",)

CLEAN_ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
MODEL_PATH_MAP = {
    "mistral": CLEAN_ROOT / "Model/Mistral-7B-v0.1",
    "qwen": CLEAN_ROOT / "Model/Qwen-7B-Chat",
    "gemma": CLEAN_ROOT / "Model/gemma-2-9b-it",
    "chatglm": CLEAN_ROOT / "Model/chatglm3-6b",
    "chemllm": CLEAN_ROOT / "Model/ChemLLM-7B-Chat",
}
TARGET_MODULES = {
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gemma": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "chemllm": ["wqkv", "wo", "w1", "w2", "w3"],
    "chatglm": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mask_signal_word(record: dict, rng: random.Random, prob: float) -> dict:
    if prob <= 0.0 or rng.random() >= prob:
        return record
    r2 = json.loads(json.dumps(record))
    for m in r2["messages"]:
        if m["role"] == "user":
            m["content"] = "\n".join(l for l in m["content"].splitlines() if not l.startswith("- Signal_Word:"))
    return r2


def make_extended_nosig_record(record: dict) -> dict:
    """Strip GHS signal words while retaining optional measured physicochemical properties (Fig. 3a Extended)."""
    r2 = json.loads(json.dumps(record))
    out_msgs = []
    for m in r2["messages"]:
        if m["role"] != "user":
            out_msgs.append(dict(m))
            continue
        new_lines = [line for line in m["content"].splitlines() if not line.startswith(SIGNAL_PREFIXES)]
        out_msgs.append({"role": "user", "content": "\n".join(new_lines)})
    r2["messages"] = out_msgs
    return r2


def make_core_only_record(record: dict) -> dict:
    """Strip signal words and optional measured properties to match Disc core-only evaluation."""
    r2 = json.loads(json.dumps(record))
    out_msgs = []
    for m in r2["messages"]:
        if m["role"] != "user":
            out_msgs.append(dict(m))
            continue
        new_lines = [
            line for line in m["content"].splitlines()
            if not line.startswith(SIGNAL_PREFIXES) and not line.startswith(OPTIONAL_PHYSCHEM_PREFIXES)
        ]
        out_msgs.append({"role": "user", "content": "\n".join(new_lines)})
    r2["messages"] = out_msgs
    return r2


def render_prompt_text(messages: list[dict], tokenizer) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    chunks = [f"{m['role'].upper()}: {m['content']}" for m in messages]
    chunks.append("ASSISTANT:")
    return "\n\n".join(chunks)


def render_full_text(messages: list[dict], tokenizer) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            pass
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


class SFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 1024):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        msgs = self.records[idx]["messages"]
        prompt_text = render_prompt_text(msgs[:-1], self.tokenizer)
        full_text = render_full_text(msgs, self.tokenizer)
        full_tok = self.tokenizer(full_text, truncation=True, max_length=self.max_length, add_special_tokens=False)
        prompt_tok = self.tokenizer(prompt_text, truncation=True, max_length=self.max_length, add_special_tokens=False)
        inp = full_tok["input_ids"]
        att = full_tok["attention_mask"]
        lbl = inp.copy()
        plen = min(len(prompt_tok["input_ids"]), len(lbl))
        lbl[:plen] = [IGNORE_INDEX] * plen
        return {"input_ids": inp, "attention_mask": att, "labels": lbl}


def collate_sft(features: list[dict], pad_id: int):
    ml = max(len(f["input_ids"]) for f in features)
    return {
        "input_ids": torch.tensor([f["input_ids"] + [pad_id] * (ml - len(f["input_ids"])) for f in features], dtype=torch.long),
        "attention_mask": torch.tensor([f["attention_mask"] + [0] * (ml - len(f["attention_mask"])) for f in features], dtype=torch.long),
        "labels": torch.tensor([f["labels"] + [IGNORE_INDEX] * (ml - len(f["labels"])) for f in features], dtype=torch.long),
    }


def common_binary_prefix(a: list[int], b: list[int]):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    if len(a) - n != 1 or len(b) - n != 1 or a[-1] == b[-1]:
        raise ValueError(f"Non-single-token binary diff: {a} vs {b}")
    return a[:n], [a[n], b[n]]


@torch.inference_mode()
def score_record_kv(record: dict, tokenizer, model, device: torch.device) -> dict:
    """Constrained binary token scoring with a cache and fallback."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in record["messages"] if m["role"] != "assistant"]
    prompt = render_prompt_text(msgs, tokenizer)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=True, max_length=1024)

    # First forward pass over prompt to initialize KV cache (with safe fallback for custom caches)
    use_kv = True
    try:
        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(input_ids=ids_t, use_cache=True)
        past = out.past_key_values
    except Exception:
        use_kv = False
        past = None
    prev_json_ids: list[int] = []

    prefix = " {"
    probs, chosen = {}, {}
    for j, key in enumerate(SORTED_KS):
        current = prefix + json.dumps(key) + ": "
        cand0 = tokenizer.encode(current + "0", add_special_tokens=False)
        cand1 = tokenizer.encode(current + "1", add_special_tokens=False)
        common, options = common_binary_prefix(cand0, cand1)

        # Verify monotonic token prefix extension; if BPE merges or custom cache fails, fallback cleanly
        logits = None
        if use_kv and past is not None and common[:len(prev_json_ids)] == prev_json_ids:
            try:
                delta_ids = common[len(prev_json_ids):]
                if delta_ids:
                    out = model(input_ids=torch.tensor([delta_ids], dtype=torch.long, device=device), past_key_values=past, use_cache=True)
                    past = out.past_key_values
                logits = out.logits[0, -1].float()
                prev_json_ids = list(common)
            except Exception:
                use_kv = False
                past = None
        if logits is None:
            full_t = torch.tensor([prompt_ids + common], dtype=torch.long, device=device)
            out = model(input_ids=full_t, use_cache=use_kv)
            past = out.past_key_values if use_kv else None
            logits = out.logits[0, -1].float()
            prev_json_ids = list(common)

        p = torch.softmax(logits[options], 0)[1].item()
        probs[key] = round(float(p), 6)
        chosen[key] = int(p >= 0.5)
        prefix = current + str(chosen[key]) + (", " if j < 8 else "}")
    return {"id": str(record["id"]), "probabilities": probs, "labels": chosen}


def quick_f1(records: list[dict], scored: list[dict], masked: bool = False) -> dict:
    yt = np.array([[int(r["labels"][k]) if r["labels"][k] is not None else 0 for k in KS] for r in records], int)
    m = np.array([[1 if r["labels"][k] is not None else 0 for k in KS] for r in records], bool) if masked else np.ones_like(yt, bool)
    yp = np.array([[int(s["labels"][k]) for k in KS] for s in scored], int)
    a, b = yt[m], yp[m]
    tp, fp, fn = ((a == 1) & (b == 1)).sum(), ((a == 0) & (b == 1)).sum(), ((a == 1) & (b == 0)).sum()
    mf1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1s = []
    for j in range(9):
        mj = m[:, j]
        aj, bj = yt[mj, j], yp[mj, j]
        ltp, lfp, lfn = ((aj == 1) & (bj == 1)).sum(), ((aj == 0) & (bj == 1)).sum(), ((aj == 1) & (bj == 0)).sum()
        f1s.append(2 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
    return {"micro_f1": round(100 * mf1, 2), "macro_f1": round(100 * float(np.mean(f1s)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_PATH_MAP.keys()), default="mistral")
    ap.add_argument("--split", choices=["main", "scaffold"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--raw-train", action="store_true")
    ap.add_argument("--mask-signal", type=float, default=0.0)
    ap.add_argument("--field-mode", choices=["full", "extended_nosig", "core_nosig"], default="full")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    if not args.run_name or args.run_name in (".", "..") or Path(args.run_name).name != args.run_name:
        ap.error("Use one directory name for --run-name")

    out_dir = CLEAN_ROOT / "runs" / args.run_name
    if (out_dir / "DONE.json").exists():
        print(f"[{args.run_name}] Already DONE, skipping.", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    set_seed(args.seed)
    device = torch.device("cuda:0")

    data_dir = CLEAN_ROOT / "data" / args.split
    train_file = "train_raw9244.jsonl" if args.raw_train else "train.jsonl"
    train_rows = read_jsonl(data_dir / train_file)
    val_rows = read_jsonl(data_dir / "val.jsonl")
    test_rows = read_jsonl(data_dir / "test.jsonl")
    if args.field_mode == "extended_nosig":
        train_rows = [make_extended_nosig_record(r) for r in train_rows]
        val_rows = [make_extended_nosig_record(r) for r in val_rows]
        test_rows = [make_extended_nosig_record(r) for r in test_rows]
    elif args.field_mode == "core_nosig":
        train_rows = [make_core_only_record(r) for r in train_rows]
        val_rows = [make_core_only_record(r) for r in val_rows]
        test_rows = [make_core_only_record(r) for r in test_rows]
    elif args.mask_signal > 0.0:
        mrng = random.Random(args.seed)
        train_rows = [mask_signal_word(r, mrng, args.mask_signal) for r in train_rows]
    nite_rows = read_jsonl(CLEAN_ROOT / "data/nite/nite_external.jsonl") if args.split == "main" else None

    base_path = MODEL_PATH_MAP[args.model]
    trust_rc = args.model in ("chatglm", "chemllm")
    use_fast_tok = not trust_rc
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), use_fast=use_fast_tok, trust_remote_code=trust_rc)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = tokenizer.pad_token_id

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=False)
    attn_impl = "sdpa" if args.model in ("mistral", "qwen") else None
    dtype_kw = "torch_dtype" if transformers.__version__.startswith("4.") else "dtype"
    load_kwargs = {"quantization_config": bnb_cfg, dtype_kw: torch.bfloat16, "device_map": {"": 0}, "trust_remote_code": trust_rc}
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(str(base_path), **load_kwargs)
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = pad_id

    if not args.zero_shot_only:
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if total_vram_gb >= 40.0 and args.model != "gemma" and args.batch_size == 8 and args.grad_accum == 2:
            args.batch_size, args.grad_accum = 16, 1
        gc_kwargs = {"use_reentrant": False} if args.model != "chemllm" else None
        if gc_kwargs is not None:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kwargs)
        else:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        elif hasattr(model, "get_input_embeddings"):
            def _make_inputs_require_grad(module, input, output):
                if torch.is_tensor(output):
                    output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(_make_inputs_require_grad)
        lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=TARGET_MODULES[args.model], task_type=TaskType.CAUSAL_LM)
        model = get_peft_model(model, lora_cfg)
        if args.model == "chemllm" and hasattr(model, "get_input_embeddings"):
            def _req_grad_hook(module, inp, out):
                if torch.is_tensor(out):
                    out.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(_req_grad_hook)
        train_ds = SFTDataset(train_rows, tokenizer, max_length=1024)

        local_tmp = Path(tempfile.mkdtemp(prefix="chemhazard-gen-"))
        local_tmp.mkdir(parents=True, exist_ok=True)
        t_args = TrainingArguments(
            output_dir=str(local_tmp),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            bf16=True,
            logging_steps=100,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            remove_unused_columns=False,
            dataloader_num_workers=2,
        )
        trainer = Trainer(model=model, args=t_args, train_dataset=train_ds, data_collator=lambda f: collate_sft(f, pad_id))
        print(f"[{args.run_name}] START Gen SFT model={args.model} split={args.split} seed={args.seed} n={len(train_rows)} mask={args.mask_signal}", flush=True)
        trainer.train()
        model.save_pretrained(str(out_dir / "adapter"))
        shutil.rmtree(local_tmp, ignore_errors=True)

    train_sec = round(time.time() - t0, 1)
    model.eval()
    summary = {
        "run_name": args.run_name, "model": args.model, "split": args.split, "seed": args.seed,
        "raw_train": args.raw_train, "mask_signal": args.mask_signal, "field_mode": args.field_mode,
        "zero_shot_only": args.zero_shot_only,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "train_elapsed_sec": train_sec,
        "quick_metrics_at_050": {},
    }

    # The pipeline runs the dedicated no-cache scorer in a fresh process.
    if args.model == "chatglm" and os.environ.get("CHEMHAZARD_DEFER_CHATGLM") == "1":
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    eval_sets = [("val_full", val_rows, False), ("test_full", test_rows, False)]
    if args.field_mode == "extended_nosig":
        eval_sets.append(("test_core", [make_core_only_record(r) for r in test_rows], False))
    elif args.split == "main" and args.model == "mistral" and not args.raw_train and not args.zero_shot_only and args.mask_signal == 0.0 and args.field_mode == "full":
        eval_sets.append(("test_core", [make_core_only_record(r) for r in test_rows], False))
    if nite_rows is not None and args.field_mode == "full":
        eval_sets.append(("nite", nite_rows, True))

    for tag, recs, masked in eval_sets:
        ts = time.time()
        scored = []
        for idx, r in enumerate(recs):
            scored.append(score_record_kv(r, tokenizer, model, device))
            if (idx + 1) % 300 == 0 or (idx + 1) == len(recs):
                print(f"[{args.run_name}] scored {tag} {idx+1}/{len(recs)} ({time.time()-ts:.1f}s)", flush=True)
        (out_dir / f"{tag}_probs.jsonl").write_text("\n".join(json.dumps(x) for x in scored) + "\n", encoding="utf-8")
        summary["quick_metrics_at_050"][tag] = quick_f1(recs, scored, masked=masked)

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "DONE.json").write_text(json.dumps({"status": "done", "total_sec": summary["total_elapsed_sec"]}), encoding="utf-8")
    print(f"[{args.run_name}] COMPLETE in {summary['total_elapsed_sec']/60:.1f}m | {summary['quick_metrics_at_050']}", flush=True)


if __name__ == "__main__":
    main()
