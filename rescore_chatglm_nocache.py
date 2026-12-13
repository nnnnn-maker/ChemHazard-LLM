"""Re-score ChatGLM3-6B (SFT or Zero-Shot) with use_cache=False so ChatGLM3 position_ids are 100% exact."""
from __future__ import annotations

import os

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
SORTED_KS = sorted(KS)
CLEAN_ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
BASE_MODEL = CLEAN_ROOT / "Model/chatglm3-6b"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def render_prompt(msgs: list[dict], tok) -> str:
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs) + "\n\nASSISTANT:"


def common_binary_prefix(a: list[int], b: list[int]):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    assert len(a) - n == 1 and len(b) - n == 1 and a[-1] != b[-1]
    return a[:n], [a[n], b[n]]


@torch.inference_mode()
def score_record_nocache(record: dict, tok, model, device: torch.device) -> dict:
    msgs = [{"role": m["role"], "content": m["content"]} for m in record["messages"] if m["role"] != "assistant"]
    prompt = render_prompt(msgs, tok)
    pids = tok.encode(prompt, add_special_tokens=True, truncation=True, max_length=1024)
    prefix = " {"
    probs, chosen = {}, {}
    for j, key in enumerate(SORTED_KS):
        cur = prefix + json.dumps(key) + ": "
        cand0 = tok.encode(cur + "0", add_special_tokens=False)
        cand1 = tok.encode(cur + "1", add_special_tokens=False)
        common, options = common_binary_prefix(cand0, cand1)
        ids = torch.tensor([pids + common], dtype=torch.long, device=device)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        p = torch.softmax(logits[options], 0)[1].item()
        probs[key] = round(float(p), 6)
        chosen[key] = int(p >= 0.5)
        prefix = cur + str(chosen[key]) + (", " if j < 8 else "}")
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
    ap.add_argument("--mode", choices=["sft", "zs"], required=True)
    args = ap.parse_args()
    run_name = "t2_sft_chatglm" if args.mode == "sft" else "t2_zs_chatglm"
    out_dir = CLEAN_ROOT / "runs" / run_name
    t0 = time.time()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL), use_fast=False, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL), quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if args.mode == "sft":
        model = PeftModel.from_pretrained(model, str(out_dir / "adapter"))
    model.eval()

    val_rows = read_jsonl(CLEAN_ROOT / "data/main/val.jsonl")
    test_rows = read_jsonl(CLEAN_ROOT / "data/main/test.jsonl")
    nite_rows = read_jsonl(CLEAN_ROOT / "data/nite/nite_external.jsonl")

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) if (out_dir / "summary.json").exists() else {"run_name": run_name}
    summary["rescored_nocache"] = True
    summary["quick_metrics_at_050"] = {}

    for tag, recs, masked in [("val_full", val_rows, False), ("test_full", test_rows, False), ("nite", nite_rows, True)]:
        ts = time.time()
        scored = []
        for idx, r in enumerate(recs):
            scored.append(score_record_nocache(r, tok, model, device))
            if (idx + 1) % 300 == 0 or (idx + 1) == len(recs):
                print(f"[{run_name}] nocache {tag} {idx+1}/{len(recs)} ({time.time()-ts:.1f}s)", flush=True)
        (out_dir / f"{tag}_probs.jsonl").write_text("\n".join(json.dumps(x) for x in scored) + "\n", encoding="utf-8")
        summary["quick_metrics_at_050"][tag] = quick_f1(recs, scored, masked=masked)

    summary["rescore_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "DONE.json").write_text(json.dumps({"status": "done", "rescored_nocache": True}), encoding="utf-8")
    print(f"[{run_name}] RESCORE COMPLETE in {summary['rescore_elapsed_sec']/60:.1f}m | {summary['quick_metrics_at_050']}", flush=True)


if __name__ == "__main__":
    main()
