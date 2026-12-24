"""Reproduce Table S3/S6 sensitivity analyses: single-branch RareCal bootstrap, 481-cluster scaffold bootstrap, NITE 5/7-class sensitivity, and InChIKey-14 deduplication."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey

from consolidate_all_clean_results import (
    KS,
    eval_full,
    has_signal_word,
    load_p,
    load_y,
    paired_bootstrap_preds,
    read_jsonl,
    route_probs_and_preds,
    tune_routed_w_and_thr,
    tune_thrs,
)

ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()


def cluster_bootstrap_preds(
    y: np.ndarray,
    m: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        groups[cid].append(idx)
    g_list = [np.array(v, dtype=int) for v in groups.values()]
    n_g = len(g_list)
    rng = np.random.default_rng(seed)

    def _mi_ma(yy: np.ndarray, mm: np.ndarray, pp: np.ndarray) -> tuple[float, float]:
        tp = int(((yy == 1) & (pp == 1) & mm).sum())
        fp = int(((yy == 0) & (pp == 1) & mm).sum())
        fn = int(((yy == 1) & (pp == 0) & mm).sum())
        mi = 200.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s = []
        for j in range(yy.shape[1]):
            mj = mm[:, j]
            if not mj.any():
                continue
            yj, pj = yy[mj, j], pp[mj, j]
            ltp = int(((yj == 1) & (pj == 1)).sum())
            lfp = int(((yj == 0) & (pj == 1)).sum())
            lfn = int(((yj == 1) & (pj == 0)).sum())
            f1s.append(200.0 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
        return mi, float(np.mean(f1s))

    mi0, ma0 = _mi_ma(y, m, a)
    mi1, ma1 = _mi_ma(y, m, b)
    dmi, dma = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_list[k] for k in pick])
        a1, a2 = _mi_ma(y[idx], m[idx], a[idx])
        b1, b2 = _mi_ma(y[idx], m[idx], b[idx])
        dmi[i] = a1 - b1
        dma[i] = a2 - b2
    l1, h1 = np.percentile(dmi, [2.5, 97.5])
    l2, h2 = np.percentile(dma, [2.5, 97.5])
    return {
        "dMicro": round(mi0 - mi1, 2),
        "dMicro_ci95": [round(float(l1), 2), round(float(h1), 2)],
        "dMicro_sig": "+" if l1 > 0 else ("-" if h1 < 0 else "ns"),
        "dMacro": round(ma0 - ma1, 2),
        "dMacro_ci95": [round(float(l2), 2), round(float(h2), 2)],
        "dMacro_sig": "+" if l2 > 0 else ("-" if h2 < 0 else "ns"),
    }


def extract_smiles(row: dict) -> str:
    um = next(m["content"] for m in row["messages"] if m["role"] == "user")
    return next((l.split(":", 1)[1].strip() for l in um.splitlines() if l.startswith("- ConnectivitySMILES:")), "")


def load_pred_bin(path: Path) -> np.ndarray:
    rows = read_jsonl(path)
    return np.array([[int(r["labels"][k]) for k in KS] for r in rows], int)


def main() -> None:
    seeds = [123, 777, 2025]
    mt_rows = read_jsonl(ROOT / "data/main/test.jsonl")
    mv_rows = read_jsonl(ROOT / "data/main/val.jsonl")
    tr_rows = read_jsonl(ROOT / "data/main/train_raw9244.jsonl")
    ni_rows = read_jsonl(ROOT / "data/nite/nite_external.jsonl")
    sv_rows = read_jsonl(ROOT / "data/scaffold/val.jsonl")
    st_rows = read_jsonl(ROOT / "data/scaffold/test.jsonl")

    ymv, mmv = load_y(mv_rows)
    ymt, mmt = load_y(mt_rows)
    yn, mn = load_y(ni_rows)
    ysv, msv = load_y(sv_rows)
    yst, mst = load_y(st_rows)
    sw_mv = np.array([has_signal_word(r) for r in mv_rows], bool)
    sw_mt = np.array([has_signal_word(r) for r in mt_rows], bool)
    sw_sv = np.array([has_signal_word(r) for r in sv_rows], bool)
    sw_st = np.array([has_signal_word(r) for r in st_rows], bool)

    # 1. Single-branch same-calibration paired bootstrap on PubChem main test
    gen_mv = np.mean([load_p(ROOT / f"runs/main_gen_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    gen_mt = np.mean([load_p(ROOT / f"runs/main_gen_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    disc_mv_f = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    disc_mv_c = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/val_core_probs.jsonl") for s in seeds], axis=0)
    disc_mt_f = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    disc_ni = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/nite_probs.jsonl") for s in seeds], axis=0)

    t_dc_rc = tune_thrs(ymv, disc_mv_c, rare_only=True)
    w_rc, t_rc = tune_routed_w_and_thr(ymv, mmv, sw_mv, gen_mv, disc_mv_f, t_dc_rc, rare_only=True)
    _, pred_routed = route_probs_and_preds(sw_mt, gen_mt, disc_mt_f, w_rc, t_rc, t_dc_rc)
    single_branch = {
        "vs_Gen_3seed_rarecal": paired_bootstrap_preds(ymt, mmt, pred_routed, (gen_mt >= tune_thrs(ymv, gen_mv, rare_only=True)[None, :]).astype(int)),
        "vs_Disc_3seed_full_rarecal": paired_bootstrap_preds(ymt, mmt, pred_routed, (disc_mt_f >= tune_thrs(ymv, disc_mv_f, rare_only=True)[None, :]).astype(int)),
        "vs_Disc_3seed_full_valcal": paired_bootstrap_preds(ymt, mmt, pred_routed, (disc_mt_f >= tune_thrs(ymv, disc_mv_f, rare_only=False)[None, :]).astype(int)),
    }

    # 2. RDKit InChIKey-14 connectivity-block deduplication on NITE
    pub_ik14 = set()
    for r in tr_rows + mv_rows + mt_rows:
        mol = Chem.MolFromSmiles(extract_smiles(r))
        if mol is not None:
            pub_ik14.add(MolToInchiKey(mol)[:14])
    disj_idx = []
    for i, r in enumerate(ni_rows):
        mol = Chem.MolFromSmiles(extract_smiles(r))
        ik14 = MolToInchiKey(mol)[:14] if mol is not None else ""
        if not ik14 or ik14 not in pub_ik14:
            disj_idx.append(i)
    nite_ik14 = {
        "overlap_removed": len(ni_rows) - len(disj_idx),
        "disjoint_n": len(disj_idx),
        "disjoint_cells": int(mn[disj_idx].sum()),
        "metrics": eval_full(yn[disj_idx], mn[disj_idx], disc_ni[disj_idx], t_dc_rc),
    }

    # 3. NITE 7-class & 5-class sensitivity
    pred_ni = (disc_ni >= t_dc_rc[None, :]).astype(int)
    ni_ids = [str(i) for i in range(len(ni_rows))]
    nite_subsets = {}
    for label, idxs in [("7class", [0, 1, 2, 3, 6, 7, 8]), ("5class", [0, 1, 2, 6, 8])]:
        sub_res = {}
        for b in ["Core-FP-Desc-RF", "Core-TF-IDF-LR", "Core-FP-Text-RF", "FP-RF"]:
            bp = load_pred_bin(ROOT / f"baselines_sklearn/main/{b}/nite_predictions.jsonl")
            sub_res[b] = cluster_bootstrap_preds(yn[:, idxs], mn[:, idxs], pred_ni[:, idxs], bp[:, idxs], ni_ids)
        nite_subsets[label] = sub_res

    # 4. Scaffold 481-cluster Murcko bootstrap
    scaf_clusters = []
    for r in st_rows:
        mol = Chem.MolFromSmiles(extract_smiles(r))
        if mol is None:
            scaf_clusters.append("__UNPARSEABLE__")
        else:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            scaf_clusters.append(sc if sc else f"ACYCLIC_{r['id']}")

    s_gen_v = np.mean([load_p(ROOT / f"runs/scaf_gen_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    s_gen_t = np.mean([load_p(ROOT / f"runs/scaf_gen_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_vf = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_vc = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/val_core_probs.jsonl") for s in seeds], axis=0)
    s_disc_tf = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_tc = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/test_core_probs.jsonl") for s in seeds], axis=0)
    t_s_dc = tune_thrs(ysv, s_disc_vc, rare_only=False, min_pos=5)
    w_s, t_s = tune_routed_w_and_thr(ysv, msv, sw_sv, s_gen_v, s_disc_vf, t_s_dc, rare_only=False, min_pos=5)
    _, pred_s_routed = route_probs_and_preds(sw_st, s_gen_t, s_disc_tf, w_s, t_s, t_s_dc)
    pred_s_core = (s_disc_tc >= t_s_dc[None, :]).astype(int)

    scaf_cboot = {"n_clusters": len(set(scaf_clusters)), "full": {}, "core": {}}
    for b in ["FP-RF", "Classifier-Chain", "FP-Text-RF", "TF-IDF-LR", "FP-Desc-RF", "Desc-RF"]:
        bp = load_pred_bin(ROOT / f"baselines_sklearn/scaffold/{b}/test_predictions.jsonl")
        scaf_cboot["full"][b] = cluster_bootstrap_preds(yst, mst, pred_s_routed, bp, scaf_clusters)
    for b in ["Core-TF-IDF-LR", "Core-FP-Desc-RF", "Core-FP-Text-RF"]:
        bp = load_pred_bin(ROOT / f"baselines_sklearn/scaffold/{b}/test_predictions.jsonl")
        scaf_cboot["core"][b] = cluster_bootstrap_preds(yst, mst, pred_s_core, bp, scaf_clusters)

    out_path = ROOT / "sensitivity_and_cluster_audit.json"
    out_path.write_text(
        json.dumps(
            {
                "single_branch_main": single_branch,
                "nite_ik14_dedup": nite_ik14,
                "nite_subsets": nite_subsets,
                "scaffold_cluster_bootstrap": scaf_cboot,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved sensitivity & cluster audit -> {out_path}")


if __name__ == "__main__":
    main()
