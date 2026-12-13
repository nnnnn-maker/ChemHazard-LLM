"""Train the discriminative branch and its ablations."""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup, set_seed

KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
OPTIONAL_PHYSCHEM_PREFIXES = (
    "- BoilingPoint:", "- MeltingPoint:", "- FlashPoint:",
    "- VaporPressure:", "- Density:", "- WaterSolubility:", "- PhysicalState:",
)
SIGNAL_PREFIXES = ("- Signal_Word:",)

CLEAN_ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
MODEL_PATH = CLEAN_ROOT / "Model/Mistral-7B-v0.1"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_prompt(messages: list[dict]) -> str:
    chunks = [f"{m['role'].upper()}: {m['content']}" for m in messages if m["role"] != "assistant"]
    chunks.append("ASSISTANT:")
    return "\n\n".join(chunks)


def make_missing_view_messages(messages: list[dict], rng: random.Random) -> list[dict]:
    drop_all_optional = rng.random() < 0.50
    out = []
    for m in messages:
        if m["role"] != "user":
            out.append(dict(m))
            continue
        new_lines = []
        for line in m["content"].splitlines():
            if line.startswith(SIGNAL_PREFIXES):
                continue
            if line.startswith(OPTIONAL_PHYSCHEM_PREFIXES):
                if drop_all_optional or (rng.random() < 0.50):
                    continue
            new_lines.append(line)
        out.append({"role": "user", "content": "\n".join(new_lines)})
    return out


def make_core_only_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] != "user":
            out.append(dict(m))
            continue
        new_lines = [
            line for line in m["content"].splitlines()
            if not line.startswith(SIGNAL_PREFIXES) and not line.startswith(OPTIONAL_PHYSCHEM_PREFIXES)
        ]
        out.append({"role": "user", "content": "\n".join(new_lines)})
    return out


class EvalDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 1024, core_only: bool = False):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.core_only = core_only

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        msgs = make_core_only_messages(r["messages"]) if self.core_only else r["messages"]
        enc = self.tokenizer(render_prompt(msgs), truncation=True, max_length=self.max_length, add_special_tokens=True)
        return {"id": str(r["id"]), "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def collate_eval(batch: list[dict], pad_id: int) -> dict:
    ml = max(len(x["input_ids"]) for x in batch)
    return {
        "ids": [x["id"] for x in batch],
        "input_ids": torch.tensor([x["input_ids"] + [pad_id] * (ml - len(x["input_ids"])) for x in batch], dtype=torch.long),
        "attention_mask": torch.tensor([x["attention_mask"] + [0] * (ml - len(x["attention_mask"])) for x in batch], dtype=torch.long),
    }


def encode_train_batch(records: list[dict], tokenizer, pad_id: int, device: torch.device, max_length: int = 1024, missing_rng: random.Random | None = None):
    inps, attns, ys = [], [], []
    for r in records:
        msgs = make_missing_view_messages(r["messages"], missing_rng) if missing_rng is not None else r["messages"]
        enc = tokenizer(render_prompt(msgs), truncation=True, max_length=max_length, add_special_tokens=True)
        inps.append(enc["input_ids"])
        attns.append(enc["attention_mask"])
        ys.append([float(r["labels"][k]) for k in KS])
    ml = max(len(x) for x in inps)
    inp_t = torch.tensor([x + [pad_id] * (ml - len(x)) for x in inps], dtype=torch.long, device=device)
    att_t = torch.tensor([x + [0] * (ml - len(x)) for x in attns], dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.float32, device=device)
    return inp_t, att_t, y_t


class DiscClassifier(nn.Module):
    def __init__(self, base_model, hidden_size: int, num_labels: int = 9, dropout: float = 0.1, last_only: bool = False):
        super().__init__()
        self.backbone = base_model
        self.last_only = last_only
        in_dim = hidden_size if last_only else hidden_size * 2
        self.head_norm = nn.LayerNorm(in_dim, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_dim, num_labels, dtype=torch.float32)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state.float()
        last_idx = attention_mask.sum(dim=1) - 1
        last_pool = h[torch.arange(h.size(0), device=h.device), last_idx]
        if self.last_only:
            feat = last_pool
        else:
            mask_f = attention_mask.unsqueeze(-1).float()
            mean_pool = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            feat = torch.cat([mean_pool, last_pool], dim=-1)
        return self.classifier(self.dropout(self.head_norm(feat)))


class StableAsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg: float = 2.0, gamma_pos: float = 0.0, clip: float = 0.05, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.ones(len(KS)))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f, targets_f = logits.float(), targets.float()
        xs_pos = torch.sigmoid(logits_f)
        xs_neg = 1.0 - xs_pos
        xs_neg_shifted = (xs_neg + self.clip).clamp(max=1.0) if self.clip > 0 else xs_neg
        los_pos = targets_f * F.logsigmoid(logits_f) * self.pos_weight
        los_neg = (1.0 - targets_f) * torch.log(xs_neg_shifted.clamp(min=1e-7))
        pt = xs_pos * targets_f + xs_neg_shifted * (1.0 - targets_f)
        one_sided_gamma = self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
        return (-(los_pos + los_neg) * torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)).mean()


def stable_binary_kl_float32(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    z_s = student_logits.float() / temp
    z_t = teacher_logits.detach().float() / temp
    p_t = torch.sigmoid(z_t)
    kl = (F.binary_cross_entropy_with_logits(z_s, p_t, reduction="none") - F.binary_cross_entropy_with_logits(z_t, p_t, reduction="none")).clamp(min=0.0)
    return kl.mean() * (temp * temp)


@torch.inference_mode()
def predict_split(model: nn.Module, records: list[dict], tokenizer, pad_id: int, device: torch.device, core_only: bool, batch_size: int = 32):
    model.eval()
    ds = EvalDataset(records, tokenizer, max_length=1024, core_only=core_only)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_eval(b, pad_id))
    all_ids, all_probs = [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        all_ids.extend(batch["ids"])
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.vstack(all_probs)
    return all_ids, probs


def save_probs_jsonl(path: Path, ids: list[str], probs: np.ndarray):
    lines = [
        json.dumps({"id": cid, "probabilities": {k: round(float(probs[i, j]), 6) for j, k in enumerate(KS)}})
        for i, cid in enumerate(ids)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def quick_f1(records: list[dict], probs: np.ndarray, thr: float = 0.50, masked: bool = False) -> dict:
    yt = np.array([[int(r["labels"][k]) if r["labels"][k] is not None else 0 for k in KS] for r in records], int)
    m = np.array([[1 if r["labels"][k] is not None else 0 for k in KS] for r in records], bool) if masked else np.ones_like(yt, bool)
    yp = (probs >= thr).astype(int)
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
    ap.add_argument("--split", choices=["main", "scaffold"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ablation", choices=["full", "no_dualview", "no_kl", "bce", "last_only"], default="full")
    ap.add_argument("--run-name", type=str, required=True)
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
    rng = random.Random(args.seed)
    device = torch.device("cuda:0")

    data_dir = CLEAN_ROOT / "data" / args.split
    train_rows = read_jsonl(data_dir / "train.jsonl")
    val_rows = read_jsonl(data_dir / "val.jsonl")
    test_rows = read_jsonl(data_dir / "test.jsonl")
    nite_rows = read_jsonl(CLEAN_ROOT / "data/nite/nite_external.jsonl") if args.split == "main" else None

    y_train = np.array([[int(r["labels"][k]) for k in KS] for r in train_rows], dtype=float)
    pos_w = np.clip(np.sqrt((len(y_train) - y_train.sum(0)) / np.maximum(y_train.sum(0), 1.0)), 1.0, 2.0)

    base_path = MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(str(base_path), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=False)
    backbone = AutoModel.from_pretrained(str(base_path), quantization_config=bnb_cfg, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    backbone.config.pad_token_id = pad_id
    # Always enable gradient checkpointing for dual-view safety; use bs=16x1 on >=40GB cards!
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_vram_gb >= 40.0 and args.batch_size == 8 and args.grad_accum == 2:
        args.batch_size, args.grad_accum = 16, 1
    backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type=TaskType.FEATURE_EXTRACTION)
    backbone = get_peft_model(backbone, lora_cfg)

    last_only = (args.ablation == "last_only")
    model = DiscClassifier(backbone, backbone.config.hidden_size, num_labels=len(KS), dropout=0.1, last_only=last_only).to(device)

    pos_w_t = torch.tensor(pos_w, dtype=torch.float32, device=device)
    if args.ablation == "bce":
        criterion = lambda logits, y: F.binary_cross_entropy_with_logits(logits.float(), y.float(), pos_weight=pos_w_t)
    else:
        criterion = StableAsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05, pos_weight=pos_w_t).to(device)

    dual_prob = 0.0 if args.ablation == "no_dualview" else 0.40
    kl_weight = 0.0 if args.ablation in ("no_dualview", "no_kl") else 0.50

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    optimizer = torch.optim.AdamW([{"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01}, {"params": head_params, "lr": 4.5e-4, "weight_decay": 0.01}])

    steps_per_epoch = int(np.ceil(len(train_rows) / args.batch_size))
    opt_steps_per_epoch = int(np.ceil(steps_per_epoch / args.grad_accum))
    total_opt_steps = opt_steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.05 * total_opt_steps), num_training_steps=total_opt_steps)

    print(f"[{args.run_name}] START split={args.split} seed={args.seed} abl={args.ablation} n={len(train_rows)} bs={args.batch_size}x{args.grad_accum} opt_steps={total_opt_steps}", flush=True)

    global_opt_step = 0
    for ep in range(args.epochs):
        model.train()
        idxs = list(range(len(train_rows)))
        rng.shuffle(idxs)
        optimizer.zero_grad(set_to_none=True)
        ep_loss, n_micro = 0.0, 0
        t_ep = time.time()
        for step_i in range(0, len(idxs), args.batch_size):
            batch_recs = [train_rows[k] for k in idxs[step_i:step_i + args.batch_size]]
            inp_o, att_o, y_b = encode_train_batch(batch_recs, tokenizer, pad_id, device)
            use_dual = (dual_prob > 0.0) and (rng.random() < dual_prob)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_o = model(inp_o, att_o)
            loss_o = criterion(logits_o, y_b)

            if use_dual:
                inp_m, att_m, _ = encode_train_batch(batch_recs, tokenizer, pad_id, device, missing_rng=rng)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_m = model(inp_m, att_m)
                loss_m = criterion(logits_m, y_b)
                loss = 0.5 * loss_o + 0.5 * loss_m
                if kl_weight > 0.0:
                    loss = loss + kl_weight * stable_binary_kl_float32(logits_m, logits_o, temp=2.0)
            else:
                loss = loss_o

            (loss / args.grad_accum).backward()
            ep_loss += float(loss.detach().item())
            n_micro += 1

            if (n_micro % args.grad_accum == 0) or (step_i + args.batch_size >= len(idxs)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1
                if global_opt_step % 100 == 0 or global_opt_step == total_opt_steps:
                    elapsed = time.time() - t0
                    eta = elapsed / global_opt_step * (total_opt_steps - global_opt_step)
                    vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                    print(f"[{args.run_name}] ep={ep+1} step={global_opt_step}/{total_opt_steps} loss={ep_loss/n_micro:.4f} vram={vram:.2f}GB elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)

        print(f"[{args.run_name}] Epoch {ep+1} done in {(time.time()-t_ep)/60:.1f}m", flush=True)

    # Save weights to local then copy to NFS
    adapter_dir = out_dir / "adapter"
    model.backbone.save_pretrained(str(adapter_dir))
    torch.save({"head_norm": model.head_norm.state_dict(), "classifier": model.classifier.state_dict(), "last_only": last_only}, out_dir / "cls_head.pt")

    # Fast batched inference on all splits
    print(f"[{args.run_name}] Running batched inference...", flush=True)
    summary = {
        "run_name": args.run_name, "split": args.split, "seed": args.seed, "ablation": args.ablation,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "train_elapsed_sec": round(time.time() - t0, 1),
        "quick_metrics_at_050": {},
    }
    for tag, recs, core_flag, masked in [
        ("val_full", val_rows, False, False),
        ("val_core", val_rows, True, False),
        ("test_full", test_rows, False, False),
        ("test_core", test_rows, True, False),
    ]:
        ids, probs = predict_split(model, recs, tokenizer, pad_id, device, core_only=core_flag)
        save_probs_jsonl(out_dir / f"{tag}_probs.jsonl", ids, probs)
        summary["quick_metrics_at_050"][tag] = quick_f1(recs, probs, thr=0.50, masked=masked)
    if nite_rows is not None:
        ids, probs = predict_split(model, nite_rows, tokenizer, pad_id, device, core_only=False)
        save_probs_jsonl(out_dir / "nite_probs.jsonl", ids, probs)
        summary["quick_metrics_at_050"]["nite"] = quick_f1(nite_rows, probs, thr=0.50, masked=True)

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "DONE.json").write_text(json.dumps({"status": "done", "total_sec": summary["total_elapsed_sec"]}), encoding="utf-8")
    print(f"[{args.run_name}] COMPLETE in {summary['total_elapsed_sec']/60:.1f}m | {summary['quick_metrics_at_050']}", flush=True)


if __name__ == "__main__":
    main()
