"""Reproduce additional paper analyses:
1. Single-branch same-calibration (RareCal) paired bootstrap on PubChem main test (Table S3A/S4A)
2. RDKit InChIKey-14 connectivity-block deduplication on NITE (Table S2)
3. NITE 7-class and 5-class sensitivity analyses with absolute metrics & paired bootstrap (Table S3E)
4. Scaffold 481-cluster Murcko paired bootstrap across all 11 Table S3C comparisons
5. Table S5a 500-resample validation bootstrap for rare-hazard threshold medians & IQRs
6. Figure 6 chemical applicability domain analysis across 4 ECFP4 Tanimoto similarity bins
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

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
AD_BINS = [(0.0, 0.35, "<0.35"), (0.35, 0.50, "0.35-0.50"), (0.50, 0.65, "0.50-0.65"), (0.65, 1.01, ">=0.65")]


def micro_macro_f1(y: np.ndarray, m: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    tp = int(((y == 1) & (p == 1) & m).sum())
    fp = int(((y == 0) & (p == 1) & m).sum())
    fn = int(((y == 1) & (p == 0) & m).sum())
    mi = 200.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1s = []
    for j in range(y.shape[1]):
        mj = m[:, j]
        if not mj.any():
            continue
        yj, pj = y[mj, j], p[mj, j]
        ltp = int(((yj == 1) & (pj == 1)).sum())
        lfp = int(((yj == 0) & (pj == 1)).sum())
        lfn = int(((yj == 1) & (pj == 0)).sum())
        f1s.append(200.0 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
    return mi, float(np.mean(f1s))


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

    mi0, ma0 = micro_macro_f1(y, m, a)
    mi1, ma1 = micro_macro_f1(y, m, b)
    dmi, dma = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_list[k] for k in pick])
        a1, a2 = micro_macro_f1(y[idx], m[idx], a[idx])
        b1, b2 = micro_macro_f1(y[idx], m[idx], b[idx])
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


def compute_max_tanimoto(train_rows: list[dict], test_rows: list[dict]) -> list[float | None]:
    tr_fps = []
    for r in train_rows:
        mol = Chem.MolFromSmiles(extract_smiles(r))
        if mol is not None:
            tr_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    max_sims: list[float | None] = []
    for r in test_rows:
        mol = Chem.MolFromSmiles(extract_smiles(r))
        if mol is None:
            max_sims.append(None)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            sims = DataStructs.BulkTanimotoSimilarity(fp, tr_fps)
            max_sims.append(float(max(sims)) if sims else 0.0)
    return max_sims


def ad_bin_eval(
    y: np.ndarray,
    m: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    max_sims: list[float | None],
) -> dict:
    valid_sims = [s for s in max_sims if s is not None]
    out = {
        "n_total": len(max_sims),
        "n_parsable": len(valid_sims),
        "median_sim": round(float(np.median(valid_sims)), 4) if valid_sims else None,
        "bins": {},
    }
    for lo, hi, label in AD_BINS:
        idx = [i for i, s in enumerate(max_sims) if s is not None and lo <= s < hi]
        entry = {"n": len(idx), "micro_f1": {}}
        if idx:
            ii = np.array(idx, dtype=int)
            for name, pred in preds_by_model.items():
                mi, _ = micro_macro_f1(y[ii], m[ii], pred[ii])
                entry["micro_f1"][name] = round(mi, 2)
        out["bins"][label] = entry
    return out


def bootstrap_rare_thresholds(
    ymv: np.ndarray,
    sw_mv: np.ndarray,
    p_blend_mv: np.ndarray,
    disc_mv_c: np.ndarray,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict:
    """Table S5a: 500-resample validation bootstrap for rare-label thresholds (oxidizing & gas_under_pressure)."""
    rng = np.random.default_rng(seed)
    n = len(ymv)
    rare_idxs = {"oxidizing": 1, "gas_under_pressure": 2}
    res = {"n_boot": n_boot, "seed": seed, "fusion_path": {}, "disc_core_path": {}}
    sw_idx = np.where(sw_mv)[0]
    for path_name, probs, pool in [
        ("fusion_path", p_blend_mv, sw_idx),
        ("disc_core_path", disc_mv_c, np.arange(n)),
    ]:
        draws = {k: [] for k in rare_idxs}
        for _ in range(n_boot):
            pick = rng.choice(pool, size=len(pool), replace=True)
            thrs = tune_thrs(ymv[pick], probs[pick], rare_only=True)
            for k, j in rare_idxs.items():
                draws[k].append(float(thrs[j]))
        for k, vals in draws.items():
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            res[path_name][k] = {
                "median": round(float(q50), 2),
                "q25": round(float(q25), 2),
                "q75": round(float(q75), 2),
                "iqr": round(float(q75 - q25), 2),
            }
    return res


def main() -> None:
    seeds = [123, 777, 2025]
    mt_rows = read_jsonl(ROOT / "data/main/test.jsonl")
    mv_rows = read_jsonl(ROOT / "data/main/val.jsonl")
    tr_rows = read_jsonl(ROOT / "data/main/train_raw9244.jsonl")
    ni_rows = read_jsonl(ROOT / "data/nite/nite_external.jsonl")
    str_rows = read_jsonl(ROOT / "data/scaffold/train.jsonl")
    # Deduplicate oversampled scaffold train records by compound id
    seen_s = set()
    str_unique = []
    for r in str_rows:
        if r["id"] not in seen_s:
            seen_s.add(r["id"])
            str_unique.append(r)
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

    # 3. NITE 7-class & 5-class sensitivity (absolute metrics + paired bootstrap)
    pred_ni = (disc_ni >= t_dc_rc[None, :]).astype(int)
    ni_ids = [str(i) for i in range(len(ni_rows))]
    nite_subsets = {}
    for label, idxs in [("7class", [0, 1, 2, 3, 6, 7, 8]), ("5class", [0, 1, 2, 6, 8])]:
        mi_ours, ma_ours = micro_macro_f1(yn[:, idxs], mn[:, idxs], pred_ni[:, idxs])
        sub_res = {
            "ChemHazard_LLM": {"micro_f1": round(mi_ours, 2), "macro_f1": round(ma_ours, 2)},
            "paired_vs_baselines": {},
        }
        for b in ["Core-FP-Desc-RF", "Core-TF-IDF-LR", "Core-FP-Text-RF", "FP-RF"]:
            bp = load_pred_bin(ROOT / f"baselines_sklearn/main/{b}/nite_predictions.jsonl")
            mi_b, ma_b = micro_macro_f1(yn[:, idxs], mn[:, idxs], bp[:, idxs])
            entry = cluster_bootstrap_preds(yn[:, idxs], mn[:, idxs], pred_ni[:, idxs], bp[:, idxs], ni_ids)
            entry["baseline_micro_f1"] = round(mi_b, 2)
            entry["baseline_macro_f1"] = round(ma_b, 2)
            sub_res["paired_vs_baselines"][b] = entry
        nite_subsets[label] = sub_res

    # 4. Scaffold 481-cluster Murcko bootstrap (all 11 Table S3C comparisons)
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
    pred_s_gencal = (s_gen_t >= tune_thrs(ysv, s_gen_v, rare_only=False, min_pos=5)[None, :]).astype(int)

    bsum_s = json.loads((ROOT / "baselines_sklearn/scaffold_summary.json").read_text(encoding="utf-8"))
    scaf_cboot = {"n_clusters": len(set(scaf_clusters)), "full": {}, "core": {}}
    scaf_cboot["full"]["Gen-3seed-Cal"] = cluster_bootstrap_preds(yst, mst, pred_s_routed, pred_s_gencal, scaf_clusters)
    for b in ["FP-RF", "Desc-LR", "Desc-RF", "FP-Desc-RF", "Classifier-Chain", "FP-Text-RF", "TF-IDF-LR"]:
        bt = np.array([bsum_s[b]["thresholds"][k] for k in KS], float)
        bp = (load_p(ROOT / f"baselines_sklearn/scaffold/{b}/test_predictions.jsonl") >= bt[None, :]).astype(int)
        scaf_cboot["full"][b] = cluster_bootstrap_preds(yst, mst, pred_s_routed, bp, scaf_clusters)
    cp_m_val = ROOT / "runs/chemprop_matched_scaffold/val_full_probs.jsonl"
    cp_m_test = ROOT / "runs/chemprop_matched_scaffold/test_full_probs.jsonl"
    if cp_m_val.exists() and cp_m_test.exists():
        t_cpm = tune_thrs(ysv, load_p(cp_m_val), rare_only=False, min_pos=5)
        bp_cpm = (load_p(cp_m_test) >= t_cpm[None, :]).astype(int)
        scaf_cboot["full"]["Chemprop-Matched"] = cluster_bootstrap_preds(yst, mst, pred_s_routed, bp_cpm, scaf_clusters)
    cp_g_test = ROOT / "runs/graph_scaffold/Chemprop-GraphOnly/test_predictions.jsonl"
    if cp_g_test.exists():
        scaf_cboot["full"]["Chemprop-GraphOnly"] = cluster_bootstrap_preds(
            yst, mst, pred_s_routed, load_pred_bin(cp_g_test), scaf_clusters
        )
    for b in ["Core-TF-IDF-LR", "Core-FP-Desc-RF", "Core-FP-Text-RF"]:
        bt = np.array([bsum_s[b]["thresholds"][k] for k in KS], float)
        bp = (load_p(ROOT / f"baselines_sklearn/scaffold/{b}/test_predictions.jsonl") >= bt[None, :]).astype(int)
        scaf_cboot["core"][b] = cluster_bootstrap_preds(yst, mst, pred_s_core, bp, scaf_clusters)

    # 5. Table S5a 500-resample validation bootstrap for rare-label thresholds
    p_blend_mv = w_rc * gen_mv + (1.0 - w_rc) * disc_mv_f
    rare_thr_boot = bootstrap_rare_thresholds(ymv, sw_mv, p_blend_mv, disc_mv_c, n_boot=500, seed=2026)

    # 6. Figure 6 Chemical applicability domain across 4 ECFP4 Tanimoto similarity bins
    nite_sims = compute_max_tanimoto(tr_rows, ni_rows)
    scaf_sims = compute_max_tanimoto(str_unique, st_rows)
    nite_ad = ad_bin_eval(
        yn,
        mn,
        {
            "ChemHazard-LLM": pred_ni,
            "Core-FP-Desc-RF": load_pred_bin(ROOT / "baselines_sklearn/main/Core-FP-Desc-RF/nite_predictions.jsonl"),
            "FP-RF": load_pred_bin(ROOT / "baselines_sklearn/main/FP-RF/nite_predictions.jsonl"),
        },
        nite_sims,
    )
    scaf_ad = ad_bin_eval(
        yst,
        mst,
        {
            "Disc-3seed-Core": pred_s_core,
            "Core-FP-Desc-RF": load_pred_bin(ROOT / "baselines_sklearn/scaffold/Core-FP-Desc-RF/test_predictions.jsonl"),
            "FP-RF": load_pred_bin(ROOT / "baselines_sklearn/scaffold/FP-RF/test_predictions.jsonl"),
        },
        scaf_sims,
    )

    out_path = ROOT / "sensitivity_and_cluster_audit.json"
    out_path.write_text(
        json.dumps(
            {
                "single_branch_main": single_branch,
                "nite_ik14_dedup": nite_ik14,
                "nite_subsets": nite_subsets,
                "scaffold_cluster_bootstrap": scaf_cboot,
                "rare_threshold_bootstrap_500": rare_thr_boot,
                "applicability_domain_tanimoto": {"nite": nite_ad, "scaffold_core": scaf_ad},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved sensitivity, cluster, threshold-boot & AD audit -> {out_path}")


if __name__ == "__main__":
    main()
