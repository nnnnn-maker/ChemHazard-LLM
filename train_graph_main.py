"""Graph-only Chemprop control for the main split."""
import os


import json
import time
from pathlib import Path

import lightning as pl
import numpy as np
import torch
from chemprop import data, models, nn as cpnn
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

KS = [
    "flammable",
    "oxidizing",
    "gas_under_pressure",
    "corrosive",
    "acute_toxicity",
    "irritant_harmful",
    "cmr",
    "stot",
    "environmental_hazard",
]


def parse_smiles(user_text: str) -> str:
    for line in user_text.splitlines():
        if line.startswith("- ConnectivitySMILES:"):
            return line.split(":", 1)[1].strip()
    return ""


def load_jsonl(path: Path, allow_null: bool = False) -> dict:
    ids, smiles, y_rows, m_rows = [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        user_msg = next(m["content"] for m in r["messages"] if m["role"] == "user")
        ids.append(str(r["id"]))
        smiles.append(parse_smiles(user_msg))
        lbl = r["labels"]
        yr, mr = [], []
        for k in KS:
            v = lbl.get(k)
            if v is None:
                if not allow_null:
                    raise ValueError(f"Null label in {path.name}")
                yr.append(0.0)
                mr.append(0)
            else:
                yr.append(float(v))
                mr.append(1)
        y_rows.append(yr)
        m_rows.append(mr)
    return {
        "ids": ids,
        "smiles": smiles,
        "y": np.asarray(y_rows, dtype=np.float32),
        "mask": np.asarray(m_rows, dtype=int),
    }


def pubchem_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    f1s, per = [], {}
    for j, k in enumerate(KS):
        ltp = int(((yt[:, j] == 1) & (yp[:, j] == 1)).sum())
        lfp = int(((yt[:, j] == 0) & (yp[:, j] == 1)).sum())
        lfn = int(((yt[:, j] == 1) & (yp[:, j] == 0)).sum())
        lp = ltp / (ltp + lfp) if (ltp + lfp) else 0.0
        lr = ltp / (ltp + lfn) if (ltp + lfn) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        f1s.append(lf1)
        per[k] = {"f1": round(lf1, 4), "precision": round(lp, 4), "recall": round(lr, 4)}
    return {
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "micro_f1": round(mf1, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "subset_accuracy": round(float((yt == yp).all(axis=1).mean()), 4),
        "hamming_loss": round(float((yt != yp).mean()), 4),
        "per_label": per,
    }


def nite_metrics(yt: np.ndarray, mask: np.ndarray, yp: np.ndarray) -> dict:
    m = mask.astype(bool)
    a, b = yt[m], yp[m]
    tp = int(((a == 1) & (b == 1)).sum())
    fp = int(((a == 0) & (b == 1)).sum())
    fn = int(((a == 1) & (b == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    f1s, per = [], {}
    for j, k in enumerate(KS):
        mj = m[:, j]
        aj, bj = yt[mj, j], yp[mj, j]
        ltp = int(((aj == 1) & (bj == 1)).sum())
        lfp = int(((aj == 0) & (bj == 1)).sum())
        lfn = int(((aj == 1) & (bj == 0)).sum())
        lp = ltp / (ltp + lfp) if (ltp + lfp) else 0.0
        lr = ltp / (ltp + lfn) if (ltp + lfn) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        f1s.append(lf1)
        per[k] = {"f1": round(lf1, 4), "precision": round(lp, 4), "recall": round(lr, 4), "scored": int(mj.sum())}
    return {
        "scored_cells": int(m.sum()),
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "micro_f1": round(mf1, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_label": per,
    }


def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> np.ndarray:
    grid = np.round(np.arange(0.05, 0.951, 0.05), 4)
    thrs = []
    for j in range(len(KS)):
        best = (-1.0, 0.0, 0.5)
        for t in grid:
            pred = (p_val[:, j] >= t).astype(int)
            tp = int(((y_val[:, j] == 1) & (pred == 1)).sum())
            fp = int(((y_val[:, j] == 0) & (pred == 1)).sum())
            fn = int(((y_val[:, j] == 1) & (pred == 0)).sum())
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            key = (f1, -abs(float(t) - 0.5), float(t))
            if key > best:
                best = key
        thrs.append(best[2])
    return np.asarray(thrs, dtype=float)


def save_preds(path: Path, ids: list[str], probs: np.ndarray, preds: np.ndarray) -> None:
    lines = [
        json.dumps(
            {
                "id": cid,
                "probabilities": {k: float(probs[i, j]) for j, k in enumerate(KS)},
                "labels": {k: int(preds[i, j]) for j, k in enumerate(KS)},
            }
        )
        for i, cid in enumerate(ids)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_datapoints(smiles_list: list[str], y: np.ndarray | None, x_d: np.ndarray | None, is_train: bool) -> tuple[list, list[int]]:
    dps = []
    valid_indices = []
    fallback_mol = Chem.MolFromSmiles("C")
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            if is_train:
                continue
            mol = fallback_mol
        dp = data.MoleculeDatapoint(
            mol=mol,
            y=y[i] if y is not None else None,
            x_d=x_d[i] if x_d is not None else None,
        )
        dps.append(dp)
        valid_indices.append(i)
    return dps, valid_indices


def run_variant(variant_name: str, splits: dict, out_dir: Path, seed: int, max_epochs: int) -> dict:
    t0 = time.time()
    pl.seed_everything(seed, workers=True)
    featurizer = chemprop_featurizer()

    tr_dps, _ = build_datapoints(splits["train"]["smiles"], splits["train"]["y"], None, is_train=True)
    va_dps, _ = build_datapoints(splits["val"]["smiles"], splits["val"]["y"], None, is_train=False)
    te_dps, _ = build_datapoints(splits["test"]["smiles"], None, None, is_train=False)
    ni_dps, _ = build_datapoints(splits["nite"]["smiles"], None, None, is_train=False)

    tr_dset = data.MoleculeDataset(tr_dps, featurizer)
    va_dset = data.MoleculeDataset(va_dps, featurizer)
    te_dset = data.MoleculeDataset(te_dps, featurizer)
    ni_dset = data.MoleculeDataset(ni_dps, featurizer)

    x_d_transform = None
    extra_dim = 0
    tr_loader = data.build_dataloader(tr_dset, batch_size=64, shuffle=True, num_workers=2)
    va_loader = data.build_dataloader(va_dset, batch_size=128, shuffle=False, num_workers=2)
    te_loader = data.build_dataloader(te_dset, batch_size=128, shuffle=False, num_workers=2)
    ni_loader = data.build_dataloader(ni_dset, batch_size=128, shuffle=False, num_workers=2)

    mp = cpnn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    agg = cpnn.MeanAggregation()
    ffn = cpnn.BinaryClassificationFFN(n_tasks=len(KS), input_dim=mp.output_dim + extra_dim, hidden_dim=300, n_layers=2, dropout=0.1)
    mpnn = models.MPNN(mp, agg, ffn, batch_norm=True, X_d_transform=x_d_transform)

    ckpt_dir = out_dir / variant_name / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = pl.pytorch.callbacks.ModelCheckpoint(dirpath=str(ckpt_dir), monitor="val_loss", mode="min", save_top_k=1)
    early_cb = pl.pytorch.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=8)

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[ckpt_cb, early_cb],
        enable_progress_bar=False,
        logger=False,
    )
    trainer.fit(mpnn, tr_loader, va_loader)
    best_model = models.MPNN.load_from_checkpoint(ckpt_cb.best_model_path)

    def predict(loader) -> np.ndarray:
        preds = trainer.predict(best_model, loader)
        return np.vstack([p.detach().cpu().numpy() for p in preds])

    p_val = predict(va_loader)
    p_te = predict(te_loader)
    p_ni = predict(ni_loader)

    y_val = splits["val"]["y"].astype(int)
    y_te = splits["test"]["y"].astype(int)
    y_ni = splits["nite"]["y"].astype(int)
    m_ni = splits["nite"]["mask"]

    thrs = tune_thresholds(y_val, p_val)
    pred_val = (p_val >= thrs).astype(int)
    pred_te = (p_te >= thrs).astype(int)
    pred_ni = (p_ni >= thrs).astype(int)

    vdir = out_dir / variant_name
    save_preds(vdir / "val_predictions.jsonl", splits["val"]["ids"], p_val, pred_val)
    save_preds(vdir / "test_predictions.jsonl", splits["test"]["ids"], p_te, pred_te)
    save_preds(vdir / "nite_predictions.jsonl", splits["nite"]["ids"], p_ni, pred_ni)

    m_val = pubchem_metrics(y_val, pred_val)
    m_te = pubchem_metrics(y_te, pred_te)
    m_ni_cal = nite_metrics(y_ni, m_ni, pred_ni)
    m_te_05 = pubchem_metrics(y_te, (p_te >= 0.50).astype(int))
    m_ni_05 = nite_metrics(y_ni, m_ni, (p_ni >= 0.50).astype(int))

    print(
        f"DONE {variant_name:22s} ({time.time()-t0:.1f}s, best_ckpt={Path(ckpt_cb.best_model_path).name}) | "
        f"TEST: P={m_te['micro_precision']:.4f} R={m_te['micro_recall']:.4f} MiF1={m_te['micro_f1']:.4f} MaF1={m_te['macro_f1']:.4f} | "
        f"NITE: P={m_ni_cal['micro_precision']:.4f} R={m_ni_cal['micro_recall']:.4f} MiF1={m_ni_cal['micro_f1']:.4f} MaF1={m_ni_cal['macro_f1']:.4f}",
        flush=True,
    )
    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "use_descriptors": False,
        "extra_descriptor_dim": extra_dim,
        "thresholds": {k: float(thrs[j]) for j, k in enumerate(KS)},
        "val": m_val,
        "test": m_te,
        "test_at_050": m_te_05,
        "nite": m_ni_cal,
        "nite_at_050": m_ni_05,
    }


def chemprop_featurizer():
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    return SimpleMoleculeMolGraphFeaturizer()



if __name__ == "__main__":
    root = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
    split = "main"
    out = root / "runs" / ("graph_" + split)
    out.mkdir(parents=True, exist_ok=True)
    splits = {part: load_jsonl(root / "data" / split / (part + ".jsonl"))
              for part in ("train", "val", "test")}
    splits["nite"] = load_jsonl(root / "data/nite/nite_external.jsonl", allow_null=True)
    result = run_variant("Chemprop-GraphOnly", splits, out, 123, 35)
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
