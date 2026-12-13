"""Run ALL 7 Full-Input (strictly zero-Pictograms) + 3 Core-Only traditional sklearn baselines
on BOTH Main PubChem (Val / Test / NITE) and Bemis-Murcko Scaffold (Val / Test Full / Test Core-Only).
Saves complete probabilities, predictions, thresholds, and summary metrics for Table 3, Table 4, and Table S2/S6.
"""
from __future__ import annotations

import os

import json
import pathlib
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.preprocessing import StandardScaler
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
OUT_DIR = ROOT / "baselines_sklearn"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
CORE_NUM = ["MolecularWeight", "XLogP", "TPSA"]
ALL_NUM = CORE_NUM + ["BoilingPoint", "MeltingPoint", "FlashPoint", "VaporPressure", "Density", "WaterSolubility"]
CAT_COLS = ["PhysicalState", "Signal_Word"]  # STRICTLY NO Pictograms!
CORE_FIELDS = ["ConnectivitySMILES", "IUPACName", "MolecularFormula", "MolecularWeight", "XLogP", "TPSA"]


def read_jsonl(p: pathlib.Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_clean_fields(r: dict, core_only: bool = False) -> dict[str, str]:
    um = next(m["content"] for m in r["messages"] if m["role"] == "user")
    f = {}
    for line in um.splitlines():
        if line.startswith("- ") and ":" in line:
            k, v = line[2:].split(":", 1)
            f[k.strip()] = v.strip()
    f.pop("CID", None)
    f.pop("Pictograms", None)  # STRICTLY REMOVED
    if core_only:
        f = {k: v for k, v in f.items() if k in CORE_FIELDS}
    return f


def load_split(path: pathlib.Path, core_only: bool = False):
    rows = read_jsonl(path)
    ids, fields, texts, name_texts, smiles, ys, ms = [], [], [], [], [], [], []
    for r in rows:
        f = parse_clean_fields(r, core_only=core_only)
        ids.append(str(r["id"]))
        fields.append(f)
        texts.append("\n".join(f"- {k}: {v}" for k, v in f.items()))
        name_texts.append(f"IUPACName: {f.get('IUPACName', '')}\nMolecularFormula: {f.get('MolecularFormula', '')}")
        smiles.append(f.get("ConnectivitySMILES", ""))
        yr, mr = [], []
        for k in KS:
            val = r["labels"].get(k)
            if val is None:
                yr.append(0); mr.append(0)
            else:
                yr.append(int(val)); mr.append(1)
        ys.append(yr); ms.append(mr)
    return {"ids": ids, "fields": fields, "texts": texts, "name_texts": name_texts, "smiles": smiles, "y": np.array(ys, int), "mask": np.array(ms, int)}


def compute_fp(smiles_list):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    bits = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None and mol.GetNumAtoms() > 0:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), bits[i])
    return sparse.csr_matrix(bits)


def extract_num_cat(field_dicts, num_cols, cat_cols):
    num = np.full((len(field_dicts), len(num_cols)), np.nan, dtype=np.float32)
    miss = np.zeros((len(field_dicts), len(num_cols)), dtype=np.float32)
    cats = []
    for i, f in enumerate(field_dicts):
        for j, k in enumerate(num_cols):
            val = f.get(k, "")
            if val != "":
                try:
                    num[i, j] = float(val)
                except ValueError:
                    miss[i, j] = 1.0
            else:
                miss[i, j] = 1.0
        cats.append({k: (f.get(k, "") or "__missing__") for k in cat_cols})
    return num, miss, cats


def compute_ece10(yt_1d, pr_1d):
    edges = np.linspace(0.0, 1.0, 11)
    ece, n = 0.0, len(yt_1d)
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        mk = (pr_1d >= lo) & (pr_1d <= hi) if b == 9 else (pr_1d >= lo) & (pr_1d < hi)
        cnt = int(mk.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yt_1d[mk].mean()) - float(pr_1d[mk].mean()))
    return float(ece)


def eval_metrics(yt, prob, pred, mask=None):
    m = np.ones_like(yt, dtype=bool) if mask is None else mask.astype(bool)
    a, b, pr = yt[m], pred[m], np.clip(prob[m], 0.0, 1.0)
    tp, fp, fn = int(((a == 1) & (b == 1)).sum()), int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    f1s, aucs, auprcs = [], [], []
    for j in range(9):
        mj = m[:, j]
        yj, pj, prj = yt[mj, j], pred[mj, j], np.clip(prob[mj, j], 0.0, 1.0)
        ltp = int(((yj == 1) & (pj == 1)).sum())
        lfp = int(((yj == 0) & (pj == 1)).sum())
        lfn = int(((yj == 1) & (pj == 0)).sum())
        lp = ltp / (ltp + lfp) if (ltp + lfp) else 0.0
        lr = ltp / (ltp + lfn) if (ltp + lfn) else 0.0
        f1s.append(2 * lp * lr / (lp + lr) if (lp + lr) else 0.0)
        if len(np.unique(yj)) == 2:
            aucs.append(float(roc_auc_score(yj, prj)))
            auprcs.append(float(average_precision_score(yj, prj)))
    out = {
        "micro_precision": round(mp, 4),
        "micro_recall": round(mr, 4),
        "micro_f1": round(mf1, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4),
        "macro_auprc": round(float(np.mean(auprcs)), 4),
        "micro_brier": round(float(brier_score_loss(a, pr)), 4),
        "micro_ece10": round(compute_ece10(a, pr), 4),
    }
    if mask is None:
        out["subset_accuracy"] = round(float((yt == pred).all(axis=1).mean()), 4)
        out["hamming_loss"] = round(float((yt != pred).mean()), 4)
    return out


def tune_thrs(yv, pv, min_val_pos=0):
    grid = np.round(np.arange(0.05, 0.951, 0.05), 4)
    thrs = []
    for j in range(9):
        if int(yv[:, j].sum()) < min_val_pos:
            thrs.append(0.50)
            continue
        best = max((float(f1_score(yv[:, j], pv[:, j] >= t, zero_division=0)), -abs(float(t) - 0.5), float(t)) for t in grid)
        thrs.append(best[2])
    return np.array(thrs)


def get_proba(clf, X):
    pr = clf.predict_proba(X)
    if isinstance(pr, list):
        return np.column_stack([p[:, 1] if p.shape[1] > 1 else np.zeros(X.shape[0]) for p in pr])
    return pr


def save_preds(path: pathlib.Path, ids, probs, preds):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"id": cid, "probabilities": {k: round(float(probs[i, j]), 6) for j, k in enumerate(KS)}, "labels": {k: int(preds[i, j]) for j, k in enumerate(KS)}})
        for i, cid in enumerate(ids)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(split_name: str, data_dir: pathlib.Path, nite_p: pathlib.Path | None, min_val_pos: int):
    print(f"\n================ {split_name} (ZERO PICTOGRAMS) ================", flush=True)
    full_sp = {k: load_split(data_dir / f"{k}.jsonl", core_only=False) for k in ("train", "val", "test")}
    core_sp = {k: load_split(data_dir / f"{k}.jsonl", core_only=True) for k in ("train", "val", "test")}
    if nite_p is not None:
        full_sp["nite"] = load_split(nite_p, core_only=True)
        core_sp["nite"] = full_sp["nite"]

    fp = {k: compute_fp(full_sp[k]["smiles"]) for k in full_sp}

    # Full-Input (strictly NO Pictograms!)
    num_f, miss_f, cat_f = {}, {}, {}
    for k in full_sp:
        num_f[k], miss_f[k], cat_f[k] = extract_num_cat(full_sp[k]["fields"], ALL_NUM, CAT_COLS)
    imp_f = SimpleImputer(strategy="median").fit(num_f["train"])
    scl_f = StandardScaler().fit(imp_f.transform(num_f["train"]))
    dv_f = DictVectorizer(sparse=True).fit(cat_f["train"])
    desc_lr_f = {k: sparse.hstack([sparse.csr_matrix(scl_f.transform(imp_f.transform(num_f[k]))), sparse.csr_matrix(miss_f[k]), dv_f.transform(cat_f[k])], format="csr") for k in full_sp}
    desc_rf_f = {k: sparse.hstack([sparse.csr_matrix(imp_f.transform(num_f[k])), sparse.csr_matrix(miss_f[k]), dv_f.transform(cat_f[k])], format="csr") for k in full_sp}
    nvec_f = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True).fit(full_sp["train"]["name_texts"])
    name_f = {k: nvec_f.transform(full_sp[k]["name_texts"]) for k in full_sp}
    tvec_f = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True).fit(full_sp["train"]["texts"])
    text_f = {k: tvec_f.transform(full_sp[k]["texts"]) for k in full_sp}

    # Core-Only features
    num_c, miss_c = {}, {}
    for k in core_sp:
        num_c[k], miss_c[k], _ = extract_num_cat(core_sp[k]["fields"], CORE_NUM, [])
    imp_c = SimpleImputer(strategy="median").fit(num_c["train"])
    desc_rf_c = {k: sparse.hstack([sparse.csr_matrix(imp_c.transform(num_c[k])), sparse.csr_matrix(miss_c[k])], format="csr") for k in core_sp}
    tvec_c = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True).fit(core_sp["train"]["texts"])
    text_c = {k: tvec_c.transform(core_sp[k]["texts"]) for k in core_sp}

    specs = [
        ("FP-RF", fp, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "full"),
        ("Desc-LR", desc_lr_f, lambda: OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"), n_jobs=-1), "full"),
        ("Desc-RF", desc_rf_f, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "full"),
        ("FP-Desc-RF", {k: sparse.hstack([fp[k], desc_rf_f[k]], format="csr") for k in full_sp}, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "full"),
        ("Classifier-Chain", {k: sparse.hstack([fp[k], desc_rf_f[k], name_f[k]], format="csr") for k in full_sp}, lambda: ClassifierChain(RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=123), order="random", random_state=123), "full"),
        ("FP-Text-RF", {k: sparse.hstack([fp[k], desc_rf_f[k], name_f[k]], format="csr") for k in full_sp}, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "full"),
        ("TF-IDF-LR", text_f, lambda: OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=1000, solver="lbfgs"), n_jobs=-1), "full"),
        ("Core-TF-IDF-LR", text_c, lambda: OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=1000, solver="lbfgs"), n_jobs=-1), "core"),
        ("Core-FP-Desc-RF", {k: sparse.hstack([fp[k], desc_rf_c[k]], format="csr") for k in core_sp}, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "core"),
        ("Core-FP-Text-RF", {k: sparse.hstack([fp[k], desc_rf_c[k], name_f[k]], format="csr") for k in core_sp}, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=123), "core"),
    ]

    summary = {}
    for mname, feats, mk_clf, kind in specs:
        t0 = time.time()
        sp = full_sp if kind == "full" else core_sp
        clf = mk_clf()
        clf.fit(feats["train"], sp["train"]["y"])
        pv = get_proba(clf, feats["val"])
        pt = get_proba(clf, feats["test"])
        thrs = tune_thrs(sp["val"]["y"], pv, min_val_pos=min_val_pos)
        pred_v = (pv >= thrs).astype(int)
        pred_t = (pt >= thrs).astype(int)

        mdir = OUT_DIR / split_name / mname
        save_preds(mdir / "val_predictions.jsonl", sp["val"]["ids"], pv, pred_v)
        save_preds(mdir / "test_predictions.jsonl", sp["test"]["ids"], pt, pred_t)

        entry = {
            "kind": kind,
            "feature_dim": int(feats["train"].shape[1]),
            "thresholds": {KS[j]: float(thrs[j]) for j in range(9)},
            "val": eval_metrics(sp["val"]["y"], pv, pred_v),
            "test": eval_metrics(sp["test"]["y"], pt, pred_t),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if nite_p is not None:
            pn = get_proba(clf, feats["nite"])
            pred_n = (pn >= thrs).astype(int)
            save_preds(mdir / "nite_predictions.jsonl", sp["nite"]["ids"], pn, pred_n)
            entry["nite"] = eval_metrics(sp["nite"]["y"], pn, pred_n, sp["nite"]["mask"])
            print(f"  {mname:18s} ({kind:4s}, d={feats['train'].shape[1]:5d}): Test MiF1={100*entry['test']['micro_f1']:.2f} MaF1={100*entry['test']['macro_f1']:.2f} | NITE MiF1={100*entry['nite']['micro_f1']:.2f} MaF1={100*entry['nite']['macro_f1']:.2f} ({entry['elapsed_sec']}s)", flush=True)
        else:
            print(f"  {mname:18s} ({kind:4s}, d={feats['train'].shape[1]:5d}): ScafTest MiF1={100*entry['test']['micro_f1']:.2f} MaF1={100*entry['test']['macro_f1']:.2f} Sub={100*entry['test']['subset_accuracy']:.2f} AUPRC={100*entry['test']['macro_auprc']:.2f} ({entry['elapsed_sec']}s)", flush=True)
        summary[mname] = entry

    (OUT_DIR / f"{split_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main_dir = ROOT / "data/main"
    scaf_dir = ROOT / "data/scaffold"
    nite_p = ROOT / "data/nite/nite_external.jsonl"
    run_suite("main", main_dir, nite_p, min_val_pos=0)
    run_suite("scaffold", scaf_dir, None, min_val_pos=5)
    print("\nALL CLEAN ZERO-PICTOGRAMS SKLEARN BASELINES COMPLETE!", flush=True)
