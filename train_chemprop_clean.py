"""Clean zero-Pictograms Chemprop-Matched (D-MPNN + matched zero-Pictograms descriptors + 128-dim TF-IDF SVD)
for BOTH Main Split (PubChem + NITE) and Bemis-Murcko Scaffold Split.
Uses official Chemprop v2 single-scaling protocol (tr_dset & va_dset_fit normalized once; pred datasets raw X_d scaled once by X_d_transform).
"""
from __future__ import annotations

import os
import tempfile

import json
import shutil
import time
from pathlib import Path

import lightning as pl
import numpy as np
import torch
from rdkit import Chem, RDLogger
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from chemprop import data, models, nn as cpnn
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

RDLogger.DisableLog("rdApp.*")

KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
ALL_NUM = [
    "MolecularWeight", "XLogP", "TPSA",
    "BoilingPoint", "MeltingPoint", "FlashPoint", "VaporPressure", "Density", "WaterSolubility",
]
CAT_COLS = ["PhysicalState", "Signal_Word"]  # STRICTLY ZERO Pictograms!

CLEAN_ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()


def parse_clean_fields(r: dict) -> dict[str, str]:
    um = next(m["content"] for m in r["messages"] if m["role"] == "user")
    assert "Pictograms" not in um and "Direct GHS evidence" not in um, "Leakage detected!"
    f = {}
    for line in um.splitlines():
        if line.startswith("- ") and ":" in line:
            k, v = line[2:].split(":", 1)
            f[k.strip()] = v.strip()
    f.pop("CID", None)
    f.pop("Pictograms", None)
    return f


def load_jsonl(path: Path, allow_null: bool = False) -> dict:
    ids, smiles, fields, texts, y_rows, masks = [], [], [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = parse_clean_fields(r)
        ids.append(str(r["id"]))
        smiles.append(f.get("ConnectivitySMILES", ""))
        fields.append(f)
        texts.append("\n".join(f"- {k}: {v}" for k, v in f.items()))
        if allow_null:
            y_rows.append([float(r["labels"][k]) if r["labels"][k] is not None else np.nan for k in KS])
            masks.append([1 if r["labels"][k] is not None else 0 for k in KS])
        else:
            y_rows.append([float(r["labels"][k]) for k in KS])
            masks.append([1] * len(KS))
    return {
        "ids": ids, "smiles": smiles, "fields": fields, "texts": texts,
        "y": np.asarray(y_rows, dtype=np.float32),
        "mask": np.asarray(masks, dtype=int),
    }


def extract_num_cat(field_dicts: list[dict[str, str]]):
    num = np.full((len(field_dicts), len(ALL_NUM)), np.nan, dtype=np.float32)
    miss = np.zeros((len(field_dicts), len(ALL_NUM)), dtype=np.float32)
    cats = []
    for i, f in enumerate(field_dicts):
        for j, k in enumerate(ALL_NUM):
            val = f.get(k, "")
            if val != "":
                try:
                    num[i, j] = float(val)
                except ValueError:
                    miss[i, j] = 1.0
            else:
                miss[i, j] = 1.0
        cats.append({k: (f.get(k, "") or "__missing__") for k in CAT_COLS})
    return num, miss, cats


def build_matched_descriptors(splits: dict[str, dict]) -> dict[str, np.ndarray]:
    tr_num, tr_miss, tr_cat = extract_num_cat(splits["train"]["fields"])
    imp = SimpleImputer(strategy="median")
    imp.fit(tr_num)
    dv = DictVectorizer(sparse=False)
    dv.fit(tr_cat)
    tf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    tr_tf = tf.fit_transform(splits["train"]["texts"])
    svd = TruncatedSVD(n_components=128, random_state=123)
    svd.fit(tr_tf)

    descs = {}
    for k, sp in splits.items():
        num, miss, cat = extract_num_cat(sp["fields"])
        x_num = imp.transform(num).astype(np.float32)
        x_cat = dv.transform(cat).astype(np.float32)
        x_svd = svd.transform(tf.transform(sp["texts"])).astype(np.float32)
        X = np.hstack([x_num, miss, x_cat, x_svd]).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        descs[k] = X
    return descs


def build_datapoints(smiles_list: list[str], y: np.ndarray | None, x_d: np.ndarray, is_train: bool):
    dps = []
    fallback_mol = Chem.MolFromSmiles("C")
    skipped = 0
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            if is_train:
                skipped += 1
                continue
            mol = fallback_mol
        dps.append(data.MoleculeDatapoint(mol=mol, y=y[i] if y is not None else None, x_d=x_d[i]))
    return dps, skipped


def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray, min_pos: int = 0) -> np.ndarray:
    grid = np.round(np.arange(0.05, 0.951, 0.05), 4)
    thrs = []
    for j in range(len(KS)):
        if int((y_val[:, j] == 1).sum()) < min_pos:
            thrs.append(0.50)
            continue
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


def eval_pubchem(yt: np.ndarray, yp: np.ndarray, pr: np.ndarray) -> dict:
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    f1s, aucs, auprcs = [], [], []
    for j in range(9):
        ltp = int(((yt[:, j] == 1) & (yp[:, j] == 1)).sum())
        lfp = int(((yt[:, j] == 0) & (yp[:, j] == 1)).sum())
        lfn = int(((yt[:, j] == 1) & (yp[:, j] == 0)).sum())
        f1s.append(2 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
        if len(np.unique(yt[:, j])) == 2:
            aucs.append(float(roc_auc_score(yt[:, j], pr[:, j])))
            auprcs.append(float(average_precision_score(yt[:, j], pr[:, j])))
    return {
        "micro_precision": round(100 * mp, 2),
        "micro_recall": round(100 * mr, 2),
        "micro_f1": round(100 * mf1, 2),
        "macro_f1": round(100 * float(np.mean(f1s)), 2),
        "subset_accuracy": round(100 * float((yt == yp).all(axis=1).mean()), 2),
        "macro_auroc": round(100 * float(np.mean(aucs)), 2),
        "macro_auprc": round(100 * float(np.mean(auprcs)), 2),
        "micro_brier": round(float(brier_score_loss(yt.ravel(), np.clip(pr.ravel(), 0, 1))), 4),
    }


def eval_nite(yt: np.ndarray, mask: np.ndarray, yp: np.ndarray, pr: np.ndarray) -> dict:
    m = mask.astype(bool)
    a, b = yt[m], yp[m]
    tp = int(((a == 1) & (b == 1)).sum())
    fp = int(((a == 0) & (b == 1)).sum())
    fn = int(((a == 1) & (b == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    f1s, aucs, auprcs = [], [], []
    for j in range(9):
        mj = m[:, j]
        aj, bj = yt[mj, j], yp[mj, j]
        ltp = int(((aj == 1) & (bj == 1)).sum())
        lfp = int(((aj == 0) & (bj == 1)).sum())
        lfn = int(((aj == 1) & (bj == 0)).sum())
        f1s.append(2 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
        if len(np.unique(aj)) == 2:
            aucs.append(float(roc_auc_score(aj, pr[mj, j])))
            auprcs.append(float(average_precision_score(aj, pr[mj, j])))
    return {
        "micro_precision": round(100 * mp, 2),
        "micro_recall": round(100 * mr, 2),
        "micro_f1": round(100 * mf1, 2),
        "macro_f1": round(100 * float(np.mean(f1s)), 2),
        "macro_auroc": round(100 * float(np.mean(aucs)), 2),
        "macro_auprc": round(100 * float(np.mean(auprcs)), 2),
        "micro_brier": round(float(brier_score_loss(yt[m], np.clip(pr[m], 0, 1))), 4),
    }


def save_probs(path: Path, ids: list[str], probs: np.ndarray, preds: np.ndarray):
    lines = [
        json.dumps({
            "id": cid,
            "probabilities": {k: round(float(probs[i, j]), 6) for j, k in enumerate(KS)},
            "labels": {k: int(preds[i, j]) for j, k in enumerate(KS)},
        })
        for i, cid in enumerate(ids)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_split(run_name: str, split_paths: dict[str, Path], min_val_pos: int, seed: int = 123, max_epochs: int = 35):
    t0 = time.time()
    out_dir = CLEAN_ROOT / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(seed, workers=True)
    featurizer = SimpleMoleculeMolGraphFeaturizer()

    splits = {k: load_jsonl(p, allow_null=(k == "nite")) for k, p in split_paths.items()}
    descs = build_matched_descriptors(splits)

    tr_dps, skipped_tr = build_datapoints(splits["train"]["smiles"], splits["train"]["y"], descs["train"], is_train=True)
    va_dps_fit, _ = build_datapoints(splits["val"]["smiles"], splits["val"]["y"], descs["val"], is_train=False)
    va_dps_pred, _ = build_datapoints(splits["val"]["smiles"], None, descs["val"], is_train=False)
    te_dps_pred, _ = build_datapoints(splits["test"]["smiles"], None, descs["test"], is_train=False)
    ni_dps_pred, _ = build_datapoints(splits["nite"]["smiles"], None, descs["nite"], is_train=False) if "nite" in splits else ([], 0)

    tr_dset = data.MoleculeDataset(tr_dps, featurizer)
    va_dset_fit = data.MoleculeDataset(va_dps_fit, featurizer)
    va_dset_pred = data.MoleculeDataset(va_dps_pred, featurizer)
    te_dset_pred = data.MoleculeDataset(te_dps_pred, featurizer)
    ni_dset_pred = data.MoleculeDataset(ni_dps_pred, featurizer) if "nite" in splits else None

    scaler = tr_dset.normalize_inputs("X_d")
    va_dset_fit.normalize_inputs("X_d", scaler)
    x_d_transform = cpnn.ScaleTransform.from_standard_scaler(scaler)
    extra_dim = int(descs["train"].shape[1])

    tmp_tf = cpnn.ScaleTransform.from_standard_scaler(scaler)
    tmp_tf.eval()
    parity_diff = float(np.max(np.abs(tmp_tf(torch.tensor(descs["val"], dtype=torch.float32)).numpy() - np.asarray(va_dset_fit.X_d, dtype=np.float32))))
    assert parity_diff < 1e-4, f"Scaling parity mismatch: {parity_diff}"
    print(f"[{run_name}] Single-scaling parity OK ({parity_diff:.2e}), train={len(tr_dps)} (skipped={skipped_tr}), extra_dim={extra_dim}", flush=True)

    tr_loader = data.build_dataloader(tr_dset, batch_size=64, shuffle=True, num_workers=2)
    va_loader_fit = data.build_dataloader(va_dset_fit, batch_size=128, shuffle=False, num_workers=2)
    va_loader_pred = data.build_dataloader(va_dset_pred, batch_size=128, shuffle=False, num_workers=2)
    te_loader_pred = data.build_dataloader(te_dset_pred, batch_size=128, shuffle=False, num_workers=2)
    ni_loader_pred = data.build_dataloader(ni_dset_pred, batch_size=128, shuffle=False, num_workers=2) if ni_dset_pred is not None else None

    mp = cpnn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    agg = cpnn.MeanAggregation()
    ffn = cpnn.BinaryClassificationFFN(n_tasks=len(KS), input_dim=mp.output_dim + extra_dim, hidden_dim=300, n_layers=2, dropout=0.1)
    mpnn = models.MPNN(mp, agg, ffn, batch_norm=True, X_d_transform=x_d_transform)

    ckpt_dir = Path(tempfile.mkdtemp(prefix="chemhazard-cp-"))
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
    trainer.fit(mpnn, tr_loader, va_loader_fit)
    best_model = models.MPNN.load_from_checkpoint(ckpt_cb.best_model_path)

    def predict(loader):
        return np.vstack([p.detach().cpu().numpy() for p in trainer.predict(best_model, loader)])

    p_val = predict(va_loader_pred)
    p_te = predict(te_loader_pred)
    p_ni = predict(ni_loader_pred) if ni_loader_pred is not None else None

    y_val = splits["val"]["y"].astype(int)
    y_te = splits["test"]["y"].astype(int)
    thrs = tune_thresholds(y_val, p_val, min_pos=min_val_pos)

    pred_val = (p_val >= thrs).astype(int)
    pred_te = (p_te >= thrs).astype(int)
    save_probs(out_dir / "val_full_probs.jsonl", splits["val"]["ids"], p_val, pred_val)
    save_probs(out_dir / "test_full_probs.jsonl", splits["test"]["ids"], p_te, pred_te)

    summary = {
        "run_name": run_name,
        "extra_dim": extra_dim,
        "thresholds": {k: float(thrs[j]) for j, k in enumerate(KS)},
        "val": eval_pubchem(y_val, pred_val, p_val),
        "test": eval_pubchem(y_te, pred_te, p_te),
        "test_at_050": eval_pubchem(y_te, (p_te >= 0.50).astype(int), p_te),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if p_ni is not None:
        y_ni = np.nan_to_num(splits["nite"]["y"], nan=0.0).astype(int)
        m_ni = splits["nite"]["mask"]
        pred_ni = (p_ni >= thrs).astype(int)
        save_probs(out_dir / "nite_probs.jsonl", splits["nite"]["ids"], p_ni, pred_ni)
        summary["nite"] = eval_nite(y_ni, m_ni, pred_ni, p_ni)
        summary["nite_at_050"] = eval_nite(y_ni, m_ni, (p_ni >= 0.50).astype(int), p_ni)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "DONE.json").write_text(json.dumps({"status": "done", "elapsed_sec": summary["elapsed_sec"]}), encoding="utf-8")
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[{run_name}] COMPLETE in {summary['elapsed_sec']}s | TEST={summary['test']} | NITE={summary.get('nite')}", flush=True)


def main():
    run_split(
        "chemprop_matched_main",
        {
            "train": CLEAN_ROOT / "data/main/train.jsonl",
            "val": CLEAN_ROOT / "data/main/val.jsonl",
            "test": CLEAN_ROOT / "data/main/test.jsonl",
            "nite": CLEAN_ROOT / "data/nite/nite_external.jsonl",
        },
        min_val_pos=0,
    )
    run_split(
        "chemprop_matched_scaffold",
        {
            "train": CLEAN_ROOT / "data/scaffold/train.jsonl",
            "val": CLEAN_ROOT / "data/scaffold/val.jsonl",
            "test": CLEAN_ROOT / "data/scaffold/test.jsonl",
        },
        min_val_pos=5,
    )


if __name__ == "__main__":
    main()
