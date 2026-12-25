"""Test-time controlled CID ablation for saved three-seed Gen and Disc models (Table S4D).
Removes the first-line '- CID:' entry from test prompts while keeping trained weights and
validation decision rules unchanged across:
  1. PubChem main test (n=1,156): main_gen & main_disc (3 seeds)
  2. NITE external (n=1,053): main_disc (3 seeds)
  3. Unseen-scaffold core-only test (n=1,161): scaf_disc (3 seeds)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_disc_clean import (
    DiscClassifier,
    predict_split,
    quick_f1 as disc_quick_f1,
    save_probs_jsonl,
)
from train_gen_clean import (
    CLEAN_ROOT,
    MODEL_PATH_MAP,
    quick_f1 as gen_quick_f1,
    read_jsonl,
    score_record_kv,
)

CID_PREFIXES = ("- CID:",)


def strip_cid(records: list[dict]) -> list[dict]:
    out = []
    for r in records:
        r2 = json.loads(json.dumps(r))
        for m in r2["messages"]:
            if m["role"] == "user":
                m["content"] = "\n".join(
                    line for line in m["content"].splitlines()
                    if not line.startswith(CID_PREFIXES)
                )
        out.append(r2)
    return out


def verify_no_cid(records: list[dict]) -> None:
    for r in records:
        um = next(m["content"] for m in r["messages"] if m["role"] == "user")
        for line in um.splitlines():
            assert not line.startswith(CID_PREFIXES), f"CID leaked in {r['id']}: {line}"


def make_bnb_cfg() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
    )


def eval_disc_nocid(
    base_path: Path,
    tokenizer,
    pad_id: int,
    device: torch.device,
    run_names: list[str],
    eval_specs: list[tuple[str, list[dict], bool, bool]],
) -> None:
    dtype_kw = "torch_dtype" if transformers.__version__.startswith("4.") else "dtype"
    for rname in run_names:
        run_dir = CLEAN_ROOT / "runs" / rname
        adapter_dir = run_dir / "adapter"
        head_pt = run_dir / "cls_head.pt"
        if not adapter_dir.is_dir() or not head_pt.is_file():
            raise FileNotFoundError(f"Missing Disc adapter or cls_head in {run_dir}")
        if all((run_dir / f"{tag}_probs.jsonl").exists() for tag, _, _, _ in eval_specs):
            print(f"[{rname}] No-CID Disc outputs already exist, skipping.", flush=True)
            continue

        backbone = AutoModel.from_pretrained(
            str(base_path),
            quantization_config=make_bnb_cfg(),
            attn_implementation="sdpa",
            device_map={"": 0},
            **{dtype_kw: torch.bfloat16},
        )
        backbone.config.pad_token_id = pad_id
        backbone = PeftModel.from_pretrained(backbone, str(adapter_dir))
        ckpt = torch.load(str(head_pt), map_location="cpu")
        last_only = bool(ckpt.get("last_only", False))
        model = DiscClassifier(backbone, backbone.config.hidden_size, num_labels=9, dropout=0.1, last_only=last_only).to(device)
        model.head_norm.load_state_dict(ckpt["head_norm"])
        model.classifier.load_state_dict(ckpt["classifier"])
        model.eval()

        for tag, recs, core_flag, masked in eval_specs:
            out_file = run_dir / f"{tag}_probs.jsonl"
            if out_file.exists():
                continue
            ts = time.time()
            ids, probs = predict_split(model, recs, tokenizer, pad_id, device, core_only=core_flag, batch_size=32)
            save_probs_jsonl(out_file, ids, probs)
            qm = disc_quick_f1(recs, probs, thr=0.50, masked=masked)
            print(f"[{rname}] {tag} done in {time.time()-ts:.1f}s | @0.50 {qm}", flush=True)

        del model, backbone
        gc.collect()
        torch.cuda.empty_cache()


def eval_gen_nocid(
    base_path: Path,
    tokenizer,
    device: torch.device,
    run_names: list[str],
    nocid_rows: list[dict],
    orig_rows: list[dict],
) -> None:
    dtype_kw = "torch_dtype" if transformers.__version__.startswith("4.") else "dtype"
    for rname in run_names:
        run_dir = CLEAN_ROOT / "runs" / rname
        adapter_dir = run_dir / "adapter"
        out_file = run_dir / "test_full_nocid_probs.jsonl"
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Missing Gen adapter in {run_dir}")
        if out_file.exists():
            print(f"[{rname}] No-CID Gen output already exists, skipping.", flush=True)
            continue

        ts = time.time()
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_path),
            quantization_config=make_bnb_cfg(),
            attn_implementation="sdpa",
            device_map={"": 0},
            **{dtype_kw: torch.bfloat16},
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        model.eval()

        scored = []
        for idx, rec in enumerate(nocid_rows):
            scored.append(score_record_kv(rec, tokenizer, model, device))
            if (idx + 1) % 300 == 0 or (idx + 1) == len(nocid_rows):
                print(f"[{rname}] scored test_full_nocid {idx+1}/{len(nocid_rows)} ({time.time()-ts:.1f}s)", flush=True)
        out_file.write_text("\n".join(json.dumps(x) for x in scored) + "\n", encoding="utf-8")
        qm = gen_quick_f1(orig_rows, scored, masked=False)
        print(f"[{rname}] test_full_nocid COMPLETE in {(time.time()-ts)/60:.1f}m | @0.50 {qm}", flush=True)

        del model, base_model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Score saved 3-seed Gen and Disc models with CID removed at test time.")
    ap.add_argument("--phase", choices=["disc", "gen", "all"], default="all")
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
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = tokenizer.pad_token_id

    mt_rows = read_jsonl(CLEAN_ROOT / "data/main/test.jsonl")
    ni_rows = read_jsonl(CLEAN_ROOT / "data/nite/nite_external.jsonl")
    st_rows = read_jsonl(CLEAN_ROOT / "data/scaffold/test.jsonl")

    mt_nocid = strip_cid(mt_rows)
    ni_nocid = strip_cid(ni_rows)
    st_nocid = strip_cid(st_rows)
    verify_no_cid(mt_nocid)
    verify_no_cid(ni_nocid)
    verify_no_cid(st_nocid)

    if args.phase in ("disc", "all"):
        eval_disc_nocid(
            base_path, tokenizer, pad_id, device,
            [f"main_disc_seed{s}" for s in args.seeds],
            [("test_full_nocid", mt_nocid, False, False), ("nite_nocid", ni_nocid, False, True)],
        )
        eval_disc_nocid(
            base_path, tokenizer, pad_id, device,
            [f"scaf_disc_seed{s}" for s in args.seeds],
            [("test_core_nocid", st_nocid, True, False)],
        )
    if args.phase in ("gen", "all"):
        eval_gen_nocid(base_path, tokenizer, device, [f"main_gen_seed{s}" for s in args.seeds], mt_nocid, mt_rows)


if __name__ == "__main__":
    main()
