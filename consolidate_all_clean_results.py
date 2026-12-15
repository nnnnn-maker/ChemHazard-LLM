"""Evaluate the dual-branch model, ablations and baselines using saved predictions."""
from __future__ import annotations

import os

import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
KS = [
    "flammable", "oxidizing", "gas_under_pressure", "corrosive",
    "acute_toxicity", "irritant_harmful", "cmr", "stot", "environmental_hazard",
]
RARE_IDX = [KS.index("oxidizing"), KS.index("gas_under_pressure")]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_y(rows: list[dict]):
    y = np.array([[int(r["labels"][k]) if r["labels"][k] is not None else 0 for k in KS] for r in rows], int)
    m = np.array([[1 if r["labels"][k] is not None else 0 for k in KS] for r in rows], bool)
    return y, m


def load_p(path: Path) -> np.ndarray:
    rows = read_jsonl(path)
    rel = path.relative_to(ROOT)
    split = "scaffold" if rel.parts[1].startswith("scaf") or rel.parts[1].endswith("_scaffold") else "main"
    subset = path.name.split("_")[0]
    gold = ROOT / "data" / ("nite/nite_external.jsonl" if subset == "nite" else f"{split}/{subset}.jsonl")
    ids = [str(r["id"]) for r in read_jsonl(gold)]
    if not ids or len(set(ids)) != len(ids) or ids != [str(r["id"]) for r in rows]:
        raise ValueError(f"Unexpected prediction IDs or row order in {path}")
    values = np.array([[float(r["probabilities"][k]) for k in KS] for r in rows], float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"Invalid probabilities in {path}")
    return values


def get_smiles(row: dict) -> str:
    um = next(m["content"] for m in row["messages"] if m["role"] == "user")
    for line in um.splitlines():
        if line.startswith("- ConnectivitySMILES:"):
            return line.split(":", 1)[1].strip()
    return ""


def has_signal_word(row: dict) -> bool:
    um = next(m["content"] for m in row["messages"] if m["role"] == "user")
    for line in um.splitlines():
        if line.startswith("- Signal_Word:") and line.split(":", 1)[1].strip():
            return True
    return False


def compute_ece10(a: np.ndarray, pr: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    ece, n = 0.0, len(a)
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        mk = (pr >= lo) & (pr <= hi if b == 9 else pr < hi)
        cnt = int(mk.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(a[mk].mean()) - float(pr[mk].mean()))
    return float(ece)


def eval_from_pred(y: np.ndarray, m: np.ndarray, p: np.ndarray, pred: np.ndarray) -> dict:
    a, b, pr = y[m], pred[m], np.clip(p[m], 0.0, 1.0)
    tp = int(((a == 1) & (b == 1)).sum())
    fp = int(((a == 0) & (b == 1)).sum())
    fn = int(((a == 1) & (b == 0)).sum())
    tn = int(((a == 0) & (b == 0)).sum())
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else 0.0
    mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0

    per_label = {}
    f1s, aucs, auprcs = [], [], []
    for j, k in enumerate(KS):
        mj = m[:, j]
        yj, bj, prj = y[mj, j], pred[mj, j], np.clip(p[mj, j], 0.0, 1.0)
        ltp = int(((yj == 1) & (bj == 1)).sum())
        lfp = int(((yj == 0) & (bj == 1)).sum())
        lfn = int(((yj == 1) & (bj == 0)).sum())
        ltn = int(((yj == 0) & (bj == 0)).sum())
        lp = ltp / (ltp + lfp) if (ltp + lfp) else 0.0
        lr = ltp / (ltp + lfn) if (ltp + lfn) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        f1s.append(lf1)
        pos, neg = int((yj == 1).sum()), int((yj == 0).sum())
        auc = float(roc_auc_score(yj, prj)) if (pos > 0 and neg > 0) else None
        ap = float(average_precision_score(yj, prj)) if (pos > 0 and neg > 0) else None
        if auc is not None:
            aucs.append(auc)
            auprcs.append(ap)
        per_label[k] = {
            "pos": pos, "neg": neg, "na": int((~mj).sum()),
            "tp": ltp, "fp": lfp, "fn": lfn, "tn": ltn,
            "precision": round(100 * lp, 2), "recall": round(100 * lr, 2), "f1": round(100 * lf1, 2),
            "auroc": round(100 * auc, 2) if auc is not None else None,
            "auprc": round(100 * ap, 2) if ap is not None else None,
        }

    full_rows = m.all(axis=1)
    sub_acc = float(((pred[full_rows] == y[full_rows]).all(axis=1)).mean()) if full_rows.any() else None
    hamming = float((a != b).mean())
    return {
        "scored_cells": int(m.sum()),
        "micro_pre": round(100 * mp, 2),
        "micro_rec": round(100 * mr, 2),
        "micro_f1": round(100 * mf1, 2),
        "macro_f1": round(100 * float(np.mean(f1s)), 2),
        "subset_acc": round(100 * sub_acc, 2) if sub_acc is not None else None,
        "hamming": round(hamming, 4),
        "specificity": round(100 * tnr, 2),
        "macro_auroc": round(100 * float(np.mean(aucs)), 2) if aucs else None,
        "macro_auprc": round(100 * float(np.mean(auprcs)), 2) if auprcs else None,
        "n_ranking_labels": len(aucs),
        "brier": round(float(brier_score_loss(a, pr)), 4),
        "ece10": round(compute_ece10(a, pr), 4),
        "per_label": per_label,
    }


def eval_full(y: np.ndarray, m: np.ndarray, p: np.ndarray, thr: np.ndarray) -> dict:
    return eval_from_pred(y, m, p, (p >= thr[None, :]).astype(int))


def tune_thrs(y_val: np.ndarray, p_val: np.ndarray, rare_only: bool = False, min_pos: int = 0) -> np.ndarray:
    grid = np.linspace(0.05, 0.95, 91)
    best = np.full(9, 0.50)
    indices = RARE_IDX if rare_only else list(range(9))
    for j in indices:
        if int((y_val[:, j] == 1).sum()) < min_pos:
            best[j] = 0.50
            continue
        yj, pj = y_val[:, j], p_val[:, j]
        bf1, bt = -1.0, 0.50
        for t in grid:
            bj = (pj >= t).astype(int)
            tp = ((yj == 1) & (bj == 1)).sum()
            fp = ((yj == 0) & (bj == 1)).sum()
            fn = ((yj == 1) & (bj == 0)).sum()
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > bf1 or (abs(f1 - bf1) < 1e-12 and abs(t - 0.50) < abs(bt - 0.50)):
                bf1, bt = f1, float(t)
        best[j] = round(bt, 4)
    return best


def route_probs_and_preds(sw_mask: np.ndarray, p_gen: np.ndarray, p_disc_deploy: np.ndarray, w: float, thr_fus: np.ndarray, thr_disc: np.ndarray):
    """Strict sample-level deployment routing:
    - sw_mask[i] == True  -> fusion prob w * p_gen + (1 - w) * p_disc_deploy, threshold thr_fus
    - sw_mask[i] == False -> Disc prob p_disc_deploy directly, threshold thr_disc
    """
    p_fus = w * p_gen + (1.0 - w) * p_disc_deploy
    p_out = np.where(sw_mask[:, None], p_fus, p_disc_deploy)
    pred_fus = (p_fus >= thr_fus[None, :]).astype(int)
    pred_disc = (p_disc_deploy >= thr_disc[None, :]).astype(int)
    pred_out = np.where(sw_mask[:, None], pred_fus, pred_disc)
    return p_out, pred_out


def tune_routed_w_and_thr(
    y_val: np.ndarray, m_val: np.ndarray, sw_val: np.ndarray,
    p_gen: np.ndarray, p_disc: np.ndarray, thr_disc: np.ndarray,
    rare_only: bool = False, min_pos: int = 0,
):
    """Tune fusion weight w and fusion thresholds strictly on validation set under exact sample-level routing."""
    best_sc, best_w, best_t = -1.0, 0.50, np.full(9, 0.50)
    for w in np.linspace(0.0, 1.0, 21):
        pv_sw = w * p_gen[sw_val] + (1.0 - w) * p_disc[sw_val]
        tv = tune_thrs(y_val[sw_val], pv_sw, rare_only=rare_only, min_pos=min_pos)
        p_r, pred_r = route_probs_and_preds(sw_val, p_gen, p_disc, float(w), tv, thr_disc)
        ev = eval_from_pred(y_val, m_val, p_r, pred_r)
        sc = 0.5 * (ev["micro_f1"] + ev["macro_f1"])
        if sc > best_sc:
            best_sc, best_w, best_t = sc, round(float(w), 2), tv
    return best_w, best_t


def tune_always_fusion_w_and_thr(y_val: np.ndarray, m_val: np.ndarray, p_gen: np.ndarray, p_disc: np.ndarray, rare_only: bool = False, min_pos: int = 0):
    best_sc, best_w, best_t = -1.0, 0.50, np.full(9, 0.50)
    for w in np.linspace(0.0, 1.0, 21):
        pv = w * p_gen + (1.0 - w) * p_disc
        tv = tune_thrs(y_val, pv, rare_only=rare_only, min_pos=min_pos)
        ev = eval_full(y_val, m_val, pv, tv)
        sc = 0.5 * (ev["micro_f1"] + ev["macro_f1"])
        if sc > best_sc:
            best_sc, best_w, best_t = sc, round(float(w), 2), tv
    return best_w, best_t


def paired_bootstrap_preds(y: np.ndarray, m: np.ndarray, ba: np.ndarray, bb: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)

    def fast_f1(yb, mb, pred):
        a, b = yb[mb], pred[mb]
        tp = ((a == 1) & (b == 1)).sum()
        fp = ((a == 0) & (b == 1)).sum()
        fn = ((a == 1) & (b == 0)).sum()
        mf1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s = []
        for j in range(9):
            mj = mb[:, j]
            aj, bj = yb[mj, j], pred[mj, j]
            ltp = ((aj == 1) & (bj == 1)).sum()
            lfp = ((aj == 0) & (bj == 1)).sum()
            lfn = ((aj == 1) & (bj == 0)).sum()
            f1s.append(2 * ltp / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) else 0.0)
        return 100.0 * mf1, 100.0 * float(np.mean(f1s))

    mi_a0, ma_a0 = fast_f1(y, m, ba)
    mi_b0, ma_b0 = fast_f1(y, m, bb)

    dmi, dma = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mi_a, ma_a = fast_f1(y[idx], m[idx], ba[idx])
        mi_b, ma_b = fast_f1(y[idx], m[idx], bb[idx])
        dmi[i] = mi_a - mi_b
        dma[i] = ma_a - ma_b

    mi_ci = [round(float(np.percentile(dmi, 2.5)), 2), round(float(np.percentile(dmi, 97.5)), 2)]
    ma_ci = [round(float(np.percentile(dma, 2.5)), 2), round(float(np.percentile(dma, 97.5)), 2)]
    return {
        "dMicro": round(float(mi_a0 - mi_b0), 2),
        "dMicro_ci95": mi_ci,
        "dMicro_sig": "+" if mi_ci[0] > 0 else ("-" if mi_ci[1] < 0 else "ns"),
        "dMacro": round(float(ma_a0 - ma_b0), 2),
        "dMacro_ci95": ma_ci,
        "dMacro_sig": "+" if ma_ci[0] > 0 else ("-" if ma_ci[1] < 0 else "ns"),
    }


def topk_hits(y: np.ndarray, p: np.ndarray, j: int, ks=(10, 20, 50, 100, 200)) -> dict:
    order = np.argsort(-p[:, j])
    yj = y[:, j]
    total_pos = int(yj.sum())
    return {
        "total_pos": total_pos,
        **{f"top{k}": {"hits": int(yj[order[:k]].sum()), "recall": round(100 * float(yj[order[:k]].sum()) / total_pos, 2) if total_pos else 0.0} for k in ks},
    }


def main():
    t50 = np.full(9, 0.50)
    seeds = [123, 777, 2025]

    # Load ACTUAL clean zero-Pictograms splits (assert train.jsonl exists locally!)
    m_train_path = ROOT / "data/main/train.jsonl"
    assert m_train_path.exists(), f"Missing actual clean train file: {m_train_path}"
    m_train_rows = read_jsonl(m_train_path)
    m_val_rows = read_jsonl(ROOT / "data/main/val.jsonl")
    m_test_rows = read_jsonl(ROOT / "data/main/test.jsonl")
    s_val_rows = read_jsonl(ROOT / "data/scaffold/val.jsonl")
    s_test_rows = read_jsonl(ROOT / "data/scaffold/test.jsonl")
    nite_rows = read_jsonl(ROOT / "data/nite/nite_external.jsonl")

    ymv, mmv = load_y(m_val_rows)
    ymt, mmt = load_y(m_test_rows)
    ysv, msv = load_y(s_val_rows)
    yst, mst = load_y(s_test_rows)
    yn, mn = load_y(nite_rows)

    sw_mv = np.array([has_signal_word(r) for r in m_val_rows], bool)
    sw_mt = np.array([has_signal_word(r) for r in m_test_rows], bool)
    sw_sv = np.array([has_signal_word(r) for r in s_val_rows], bool)
    sw_st = np.array([has_signal_word(r) for r in s_test_rows], bool)

    # FIX ITEM 1: Exact NITE connectivity-disjoint deduplication using ACTUAL clean train + val + test
    pc_smiles = set(get_smiles(r) for r in (m_train_rows + m_val_rows + m_test_rows))
    nite_disj_idx = np.array([i for i, r in enumerate(nite_rows) if get_smiles(r) not in pc_smiles], int)
    assert len(nite_disj_idx) == 1017 and int(mn[nite_disj_idx].sum()) == 4436, (
        f"Unexpected NITE disjoint count: n={len(nite_disj_idx)}, cells={int(mn[nite_disj_idx].sum())}"
    )

    # ===================== 1. MAIN SPLIT MODELS =====================
    gen_mv = np.mean([load_p(ROOT / f"runs/main_gen_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    gen_mt = np.mean([load_p(ROOT / f"runs/main_gen_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    gen_ni = np.mean([load_p(ROOT / f"runs/main_gen_seed{s}/nite_probs.jsonl") for s in seeds], axis=0)

    disc_mv_f = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    disc_mv_c = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/val_core_probs.jsonl") for s in seeds], axis=0)
    disc_mt_f = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    disc_mt_c = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/test_core_probs.jsonl") for s in seeds], axis=0)
    disc_ni = np.mean([load_p(ROOT / f"runs/main_disc_seed{s}/nite_probs.jsonl") for s in seeds], axis=0)

    # Individual branch validation-tuned thresholds
    t_gen_rc = tune_thrs(ymv, gen_mv, rare_only=True)
    t_gen_cal = tune_thrs(ymv, gen_mv, rare_only=False)
    t_disc_f_rc = tune_thrs(ymv, disc_mv_f, rare_only=True)
    t_disc_f_cal = tune_thrs(ymv, disc_mv_f, rare_only=False)
    t_disc_c_rc = tune_thrs(ymv, disc_mv_c, rare_only=True)
    t_disc_c_cal = tune_thrs(ymv, disc_mv_c, rare_only=False)

    # FIX ITEM 2: Strict per-sample routing (Option A) tuned strictly on Val (both RareCal and Val-Cal)
    w_routed_rc, t_routed_rc = tune_routed_w_and_thr(ymv, mmv, sw_mv, gen_mv, disc_mv_f, t_disc_c_rc, rare_only=True)
    w_routed_cal, t_routed_cal = tune_routed_w_and_thr(ymv, mmv, sw_mv, gen_mv, disc_mv_f, t_disc_c_cal, rare_only=False)
    p_mt_routed_rc, pred_mt_routed_rc = route_probs_and_preds(sw_mt, gen_mt, disc_mt_f, w_routed_rc, t_routed_rc, t_disc_c_rc)
    p_mt_routed_cal, pred_mt_routed_cal = route_probs_and_preds(sw_mt, gen_mt, disc_mt_f, w_routed_cal, t_routed_cal, t_disc_c_cal)

    # Always-Fusion (unrouted ablation control for R06)
    w_af_rc, t_af_rc = tune_always_fusion_w_and_thr(ymv, mmv, gen_mv, disc_mv_f, rare_only=True)
    w_af_cal, t_af_cal = tune_always_fusion_w_and_thr(ymv, mmv, gen_mv, disc_mv_f, rare_only=False)
    p_mt_af_rc = w_af_rc * gen_mt + (1.0 - w_af_rc) * disc_mt_f
    p_mt_af_cal = w_af_cal * gen_mt + (1.0 - w_af_cal) * disc_mt_f

    # Main Baselines (7 sklearn Full + Chemprop-Matched + 3 Core-Only sklearn)
    bsum_m = json.loads((ROOT / "baselines_sklearn/main_summary.json").read_text(encoding="utf-8"))
    cp_m_sum = json.loads((ROOT / "runs/chemprop_matched_main/summary.json").read_text(encoding="utf-8"))

    def graph_scores(group, subset, labels, mask):
        directory = ROOT / "runs" / ("graph_" + group)
        meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        cuts = np.array([meta["thresholds"][key] for key in KS], float)
        probs = load_p(directory / "Chemprop-GraphOnly" / f"{subset}_predictions.jsonl")
        return eval_full(labels, mask, probs, cuts)

    graph_only = {
        "main": graph_scores("main", "test", ymt, mmt),
        "nite": graph_scores("main", "nite", yn, mn),
    }
    main_full_baselines, main_full_preds_t = {}, {}
    for bname in ["FP-RF", "Desc-LR", "Desc-RF", "FP-Desc-RF", "Classifier-Chain", "FP-Text-RF", "TF-IDF-LR"]:
        bt = np.array([bsum_m[bname]["thresholds"][k] for k in KS], float)
        bp_t = load_p(ROOT / f"baselines_sklearn/main/{bname}/test_predictions.jsonl")
        bp_n = load_p(ROOT / f"baselines_sklearn/main/{bname}/nite_predictions.jsonl")
        main_full_preds_t[bname] = (bp_t >= bt[None, :]).astype(int)
        main_full_baselines[bname] = {"test": eval_full(ymt, mmt, bp_t, bt), "nite": eval_full(yn, mn, bp_n, bt)}
    cp_mt = np.array([cp_m_sum["thresholds"][k] for k in KS], float)
    cp_mp_t = load_p(ROOT / "runs/chemprop_matched_main/test_full_probs.jsonl")
    cp_mp_n = load_p(ROOT / "runs/chemprop_matched_main/nite_probs.jsonl")
    main_full_preds_t["Chemprop-Matched"] = (cp_mp_t >= cp_mt[None, :]).astype(int)
    main_full_baselines["Chemprop-Matched"] = {"test": eval_full(ymt, mmt, cp_mp_t, cp_mt), "nite": eval_full(yn, mn, cp_mp_n, cp_mt)}

    main_core_baselines, main_core_preds_t, main_core_preds_n = {}, {}, {}
    for bname in ["Core-TF-IDF-LR", "Core-FP-Desc-RF", "Core-FP-Text-RF"]:
        bt = np.array([bsum_m[bname]["thresholds"][k] for k in KS], float)
        bp_t = load_p(ROOT / f"baselines_sklearn/main/{bname}/test_predictions.jsonl")
        bp_n = load_p(ROOT / f"baselines_sklearn/main/{bname}/nite_predictions.jsonl")
        main_core_preds_t[bname] = (bp_t >= bt[None, :]).astype(int)
        main_core_preds_n[bname] = (bp_n >= bt[None, :]).astype(int)
        main_core_baselines[bname] = {"test_core": eval_full(ymt, mmt, bp_t, bt), "nite": eval_full(yn, mn, bp_n, bt)}

    main_proposed = {
        "Gen_3seed_t50": eval_full(ymt, mmt, gen_mt, t50),
        "Gen_3seed_rarecal": eval_full(ymt, mmt, gen_mt, t_gen_rc),
        "Gen_3seed_valcal": eval_full(ymt, mmt, gen_mt, t_gen_cal),
        "Disc_3seed_full_t50": eval_full(ymt, mmt, disc_mt_f, t50),
        "Disc_3seed_full_rarecal": eval_full(ymt, mmt, disc_mt_f, t_disc_f_rc),
        "Disc_3seed_full_valcal": eval_full(ymt, mmt, disc_mt_f, t_disc_f_cal),
        # PRIMARY (Option A — 100% strict sample-level routing!)
        "ChemHazard_LLM_routed_rarecal": eval_from_pred(ymt, mmt, p_mt_routed_rc, pred_mt_routed_rc),
        "ChemHazard_LLM_routed_valcal": eval_from_pred(ymt, mmt, p_mt_routed_cal, pred_mt_routed_cal),
        # Unrouted Always-Fusion ablation controls (fixed routed parameters & independently retuned)
        "AlwaysFusion_fixed_full": eval_full(ymt, mmt, w_routed_rc * gen_mt + (1.0 - w_routed_rc) * disc_mt_f, t_routed_rc),
        "AlwaysFusion_rarecal": eval_full(ymt, mmt, p_mt_af_rc, t_af_rc),
        "AlwaysFusion_valcal": eval_full(ymt, mmt, p_mt_af_cal, t_af_cal),
        # Core-Only (100% routed to Disc)
        "Disc_3seed_core_t50": eval_full(ymt, mmt, disc_mt_c, t50),
        "Disc_3seed_core_rarecal": eval_full(ymt, mmt, disc_mt_c, t_disc_c_rc),
        "Disc_3seed_core_valcal": eval_full(ymt, mmt, disc_mt_c, t_disc_c_cal),
        # NITE External (100% missing Signal_Word -> routed to Disc; plus Always_Gen & Always_Fusion ablations)
        "NITE_Gen_3seed_t50": eval_full(yn, mn, gen_ni, t50),
        "NITE_AlwaysFusion_fixed": eval_full(yn, mn, w_routed_rc * gen_ni + (1.0 - w_routed_rc) * disc_ni, t_routed_rc),
        "NITE_AlwaysFusion_t50": eval_full(yn, mn, w_af_rc * gen_ni + (1.0 - w_af_rc) * disc_ni, t50),
        "NITE_AlwaysFusion_rarecal": eval_full(yn, mn, w_af_rc * gen_ni + (1.0 - w_af_rc) * disc_ni, t_af_rc),
        "NITE_Disc_3seed_t50": eval_full(yn, mn, disc_ni, t50),
        "NITE_Disc_3seed_rarecal": eval_full(yn, mn, disc_ni, t_disc_c_rc),
        "NITE_Disc_3seed_valcal": eval_full(yn, mn, disc_ni, t_disc_c_cal),
        # NITE Connectivity-Disjoint (n=1,017, 4,436 cells — exact clean deduplication!)
        "NITE_ConnectivityDisjoint_Disc_t50": eval_full(yn[nite_disj_idx], mn[nite_disj_idx], disc_ni[nite_disj_idx], t50),
        "NITE_ConnectivityDisjoint_Disc_rarecal": eval_full(yn[nite_disj_idx], mn[nite_disj_idx], disc_ni[nite_disj_idx], t_disc_c_rc),
    }

    # Optional Core-Only Gen & Always-Fusion routing ablation (Table S4A) when test_core_probs.jsonl are present
    gen_core_paths = [ROOT / f"runs/main_gen_seed{s}/test_core_probs.jsonl" for s in seeds]
    if all(p.is_file() for p in gen_core_paths):
        gen_mc = np.mean([load_p(p) for p in gen_core_paths], axis=0)
        main_proposed["Gen_3seed_core_t50"] = eval_full(ymt, mmt, gen_mc, t50)
        main_proposed["AlwaysFusion_fixed_core"] = eval_full(ymt, mmt, w_routed_rc * gen_mc + (1.0 - w_routed_rc) * disc_mt_c, t_routed_rc)
        main_proposed["AlwaysFusion_retuned_core"] = eval_full(ymt, mmt, w_af_rc * gen_mc + (1.0 - w_af_rc) * disc_mt_c, t_af_rc)

    # Main paired bootstraps (2,000 resamples) — BOTH strict Routed (Primary) and Always-Fusion
    main_boot_routed_rc = {}
    main_boot_routed_valcal = {}
    main_boot_af_rc = {}
    pred_af_rc = (p_mt_af_rc >= t_af_rc[None, :]).astype(int)
    for bname, bpred in main_full_preds_t.items():
        main_boot_routed_rc[bname] = paired_bootstrap_preds(ymt, mmt, pred_mt_routed_rc, bpred)
        main_boot_routed_valcal[bname] = paired_bootstrap_preds(ymt, mmt, pred_mt_routed_cal, bpred)
        main_boot_af_rc[bname] = paired_bootstrap_preds(ymt, mmt, pred_af_rc, bpred)

    main_boot_core_rc, main_boot_core_valcal = {}, {}
    main_boot_nite_t50, main_boot_nite_rc = {}, {}
    pred_dc_rc = (disc_mt_c >= t_disc_c_rc[None, :]).astype(int)
    pred_dc_cal = (disc_mt_c >= t_disc_c_cal[None, :]).astype(int)
    pred_ni_t50 = (disc_ni >= t50[None, :]).astype(int)
    pred_ni_rc = (disc_ni >= t_disc_c_rc[None, :]).astype(int)
    for bname in main_core_baselines:
        main_boot_core_rc[bname] = paired_bootstrap_preds(ymt, mmt, pred_dc_rc, main_core_preds_t[bname])
        main_boot_core_valcal[bname] = paired_bootstrap_preds(ymt, mmt, pred_dc_cal, main_core_preds_t[bname])
        main_boot_nite_t50[bname] = paired_bootstrap_preds(yn, mn, pred_ni_t50, main_core_preds_n[bname])
        main_boot_nite_rc[bname] = paired_bootstrap_preds(yn, mn, pred_ni_rc, main_core_preds_n[bname])

    # ===================== 2. TABLE 2 OPEN-SOURCE LLMS =====================
    table2 = {"zero_shot": {}, "task_adapted": {}}
    for mkey in ["qwen", "mistral", "gemma", "chatglm", "chemllm"]:
        for mode, prefix in [("zero_shot", "t2_zs"), ("task_adapted", "t2_sft")]:
            p_te = load_p(ROOT / f"runs/{prefix}_{mkey}/test_full_probs.jsonl")
            p_ni = load_p(ROOT / f"runs/{prefix}_{mkey}/nite_probs.jsonl")
            table2[mode][mkey] = {"pubchem_test": eval_full(ymt, mmt, p_te, t50), "nite": eval_full(yn, mn, p_ni, t50)}

    # ===================== 3. TIER 3 ABLATIONS + 3-SEED KL =====================
    ablations = {}
    for aname in ["main_disc_seed123", "abl_no_dualview_seed123", "abl_no_kl_seed123", "abl_bce_seed123", "abl_last_only_seed123"]:
        pf = load_p(ROOT / f"runs/{aname}/test_full_probs.jsonl")
        pc = load_p(ROOT / f"runs/{aname}/test_core_probs.jsonl")
        pn = load_p(ROOT / f"runs/{aname}/nite_probs.jsonl")
        ablations[aname] = {
            "test_full_t50": eval_full(ymt, mmt, pf, t50),
            "test_core_t50": eval_full(ymt, mmt, pc, t50),
            "nite_t50": eval_full(yn, mn, pn, t50),
        }

    nokl_mt_f = np.mean([load_p(ROOT / f"runs/abl_no_kl_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    nokl_mt_c = np.mean([load_p(ROOT / f"runs/abl_no_kl_seed{s}/test_core_probs.jsonl") for s in seeds], axis=0)
    nokl_ni = np.mean([load_p(ROOT / f"runs/abl_no_kl_seed{s}/nite_probs.jsonl") for s in seeds], axis=0)
    kl_multiseed = {
        "per_seed_nite_t50": {
            str(s): {
                "with_kl": eval_full(yn, mn, load_p(ROOT / f"runs/main_disc_seed{s}/nite_probs.jsonl"), t50),
                "without_kl": eval_full(yn, mn, load_p(ROOT / f"runs/abl_no_kl_seed{s}/nite_probs.jsonl"), t50),
            }
            for s in seeds
        },
        "ensemble3_test_full_t50": {"with_kl": eval_full(ymt, mmt, disc_mt_f, t50), "without_kl": eval_full(ymt, mmt, nokl_mt_f, t50)},
        "ensemble3_test_core_t50": {"with_kl": eval_full(ymt, mmt, disc_mt_c, t50), "without_kl": eval_full(ymt, mmt, nokl_mt_c, t50)},
        "ensemble3_nite_t50": {"with_kl": eval_full(yn, mn, disc_ni, t50), "without_kl": eval_full(yn, mn, nokl_ni, t50)},
        "boot_ensemble3_test_core_t50": paired_bootstrap_preds(ymt, mmt, (disc_mt_c >= 0.50).astype(int), (nokl_mt_c >= 0.50).astype(int)),
        "boot_ensemble3_nite_t50": paired_bootstrap_preds(yn, mn, (disc_ni >= 0.50).astype(int), (nokl_ni >= 0.50).astype(int)),
    }

    # ===================== 4. TIER 4 MASK30 (FIG. 3b) =====================
    mask30 = {}
    for s in [777, 2025]:
        mask30[f"seed{s}"] = {
            "gen_0mask_test": eval_full(ymt, mmt, load_p(ROOT / f"runs/main_gen_seed{s}/test_full_probs.jsonl"), t50),
            "gen_0mask_nite": eval_full(yn, mn, load_p(ROOT / f"runs/main_gen_seed{s}/nite_probs.jsonl"), t50),
            "gen_30mask_test": eval_full(ymt, mmt, load_p(ROOT / f"runs/main_gen_mask30_seed{s}/test_full_probs.jsonl"), t50),
            "gen_30mask_nite": eval_full(yn, mn, load_p(ROOT / f"runs/main_gen_mask30_seed{s}/nite_probs.jsonl"), t50),
        }

    # ===================== 5. TIER 2 SCAFFOLD SPLIT (WITH STRICT SAMPLE-LEVEL ROUTING) =====================
    s_gen_v = np.mean([load_p(ROOT / f"runs/scaf_gen_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    s_gen_t = np.mean([load_p(ROOT / f"runs/scaf_gen_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_vf = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/val_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_vc = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/val_core_probs.jsonl") for s in seeds], axis=0)
    s_disc_tf = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/test_full_probs.jsonl") for s in seeds], axis=0)
    s_disc_tc = np.mean([load_p(ROOT / f"runs/scaf_disc_seed{s}/test_core_probs.jsonl") for s in seeds], axis=0)

    t_s_gen_cal = tune_thrs(ysv, s_gen_v, rare_only=False, min_pos=5)
    t_s_disc_f_cal = tune_thrs(ysv, s_disc_vf, rare_only=False, min_pos=5)
    t_s_disc_c_cal = tune_thrs(ysv, s_disc_vc, rare_only=False, min_pos=5)
    t_s_disc_c_rc = tune_thrs(ysv, s_disc_vc, rare_only=True, min_pos=5)

    # Strict sample-level routed Scaffold (Option A, min_pos=5)
    w_s_routed_cal, t_s_routed_cal = tune_routed_w_and_thr(ysv, msv, sw_sv, s_gen_v, s_disc_vf, t_s_disc_c_cal, rare_only=False, min_pos=5)
    w_s_routed_rc, t_s_routed_rc = tune_routed_w_and_thr(ysv, msv, sw_sv, s_gen_v, s_disc_vf, t_s_disc_c_rc, rare_only=True, min_pos=5)
    p_st_routed_cal, pred_st_routed_cal = route_probs_and_preds(sw_st, s_gen_t, s_disc_tf, w_s_routed_cal, t_s_routed_cal, t_s_disc_c_cal)
    p_st_routed_rc, pred_st_routed_rc = route_probs_and_preds(sw_st, s_gen_t, s_disc_tf, w_s_routed_rc, t_s_routed_rc, t_s_disc_c_rc)

    # Also Always-Fusion Scaffold control
    w_s_af_cal, t_s_af_cal = tune_always_fusion_w_and_thr(ysv, msv, s_gen_v, s_disc_vf, rare_only=False, min_pos=5)
    p_st_af_cal = w_s_af_cal * s_gen_t + (1.0 - w_s_af_cal) * s_disc_tf

    bsum_s = json.loads((ROOT / "baselines_sklearn/scaffold_summary.json").read_text(encoding="utf-8"))
    cp_s_sum = json.loads((ROOT / "runs/chemprop_matched_scaffold/summary.json").read_text(encoding="utf-8"))

    scaf_full_baselines, scaf_boot_routed_cal = {}, {}
    for bname in ["FP-RF", "Desc-LR", "Desc-RF", "FP-Desc-RF", "Classifier-Chain", "FP-Text-RF", "TF-IDF-LR"]:
        bt = np.array([bsum_s[bname]["thresholds"][k] for k in KS], float)
        bp = load_p(ROOT / f"baselines_sklearn/scaffold/{bname}/test_predictions.jsonl")
        scaf_full_baselines[bname] = eval_full(yst, mst, bp, bt)
        scaf_boot_routed_cal[bname] = paired_bootstrap_preds(yst, mst, pred_st_routed_cal, (bp >= bt[None, :]).astype(int))
    cp_st = np.array([cp_s_sum["thresholds"][k] for k in KS], float)
    cp_sp = load_p(ROOT / "runs/chemprop_matched_scaffold/test_full_probs.jsonl")
    scaf_full_baselines["Chemprop-Matched"] = eval_full(yst, mst, cp_sp, cp_st)
    scaf_boot_routed_cal["Chemprop-Matched"] = paired_bootstrap_preds(yst, mst, pred_st_routed_cal, (cp_sp >= cp_st[None, :]).astype(int))

    scaf_core_baselines, scaf_boot_core = {}, {}
    pred_s_dc_cal = (s_disc_tc >= t_s_disc_c_cal[None, :]).astype(int)
    for bname in ["Core-TF-IDF-LR", "Core-FP-Desc-RF", "Core-FP-Text-RF"]:
        bt = np.array([bsum_s[bname]["thresholds"][k] for k in KS], float)
        bp = load_p(ROOT / f"baselines_sklearn/scaffold/{bname}/test_predictions.jsonl")
        scaf_core_baselines[bname] = eval_full(yst, mst, bp, bt)
        scaf_boot_core[bname] = paired_bootstrap_preds(yst, mst, pred_s_dc_cal, (bp >= bt[None, :]).astype(int))

    scaf_proposed = {
        "Gen_3seed_t50": eval_full(yst, mst, s_gen_t, t50),
        "Gen_3seed_valcal": eval_full(yst, mst, s_gen_t, t_s_gen_cal),
        "Disc_3seed_full_t50": eval_full(yst, mst, s_disc_tf, t50),
        "Disc_3seed_full_valcal": eval_full(yst, mst, s_disc_tf, t_s_disc_f_cal),
        "ChemHazard_LLM_routed_valcal": eval_from_pred(yst, mst, p_st_routed_cal, pred_st_routed_cal),
        "ChemHazard_LLM_routed_rarecal": eval_from_pred(yst, mst, p_st_routed_rc, pred_st_routed_rc),
        "AlwaysFusion_valcal": eval_full(yst, mst, p_st_af_cal, t_s_af_cal),
        "Disc_3seed_core_t50": eval_full(yst, mst, s_disc_tc, t50),
        "Disc_3seed_core_valcal": eval_full(yst, mst, s_disc_tc, t_s_disc_c_cal),
    }

    # ===================== 6. RARE-LABEL AUDIT (R09) =====================
    rare_audit = {}
    for idx in RARE_IDX:
        k = KS[idx]
        rare_audit[k] = {
            "main_test_routed_before_t50": eval_full(ymt, mmt, p_mt_routed_rc, t50)["per_label"][k],
            "main_test_routed_after_rarecal": eval_from_pred(ymt, mmt, p_mt_routed_rc, pred_mt_routed_rc)["per_label"][k],
            "main_test_routed_after_valcal": eval_from_pred(ymt, mmt, p_mt_routed_cal, pred_mt_routed_cal)["per_label"][k],
            "main_test_routed_topk": topk_hits(ymt, p_mt_routed_rc, idx),
        }

    master = {
        "audit_receipts": {
            "version": "dual_branch",
            "item1_nite_dedup_source": "data/main/{train,val,test}.jsonl",
            "item1_nite_overlap_removed": int(len(nite_rows) - len(nite_disj_idx)),
            "item1_nite_disjoint_n": int(len(nite_disj_idx)),
            "item1_nite_disjoint_cells": int(mn[nite_disj_idx].sum()),
            "item2_routing_policy": "strict_sample_level (Signal_Word present -> Fusion; Signal_Word missing -> Disc)",
            "item2_missing_signal_word_counts": {
                "main_val": int((~sw_mv).sum()),
                "main_test": int((~sw_mt).sum()),
                "scaffold_val": int((~sw_sv).sum()),
                "scaffold_test": int((~sw_st).sum()),
            },
        },
        "protocols": {
            "main_routed_w_rarecal": w_routed_rc,
            "main_routed_thrs_rarecal": {KS[i]: float(t_routed_rc[i]) for i in range(9)},
            "main_routed_w_valcal": w_routed_cal,
            "main_routed_thrs_valcal": {KS[i]: float(t_routed_cal[i]) for i in range(9)},
            "main_disc_core_thrs_rarecal": {KS[i]: float(t_disc_c_rc[i]) for i in range(9)},
            "main_disc_core_thrs_valcal": {KS[i]: float(t_disc_c_cal[i]) for i in range(9)},
            "scaf_routed_w_valcal": w_s_routed_cal,
            "scaf_routed_thrs_valcal": {KS[i]: float(t_s_routed_cal[i]) for i in range(9)},
        },
        "graph_only": dict(graph_only, scaffold=graph_scores("scaffold", "test", yst, mst)),
        "main_full_baselines": main_full_baselines,
        "main_core_baselines": main_core_baselines,
        "main_proposed": main_proposed,
        "main_bootstrap_routed_rarecal": main_boot_routed_rc,
        "main_bootstrap_routed_valcal": main_boot_routed_valcal,
        "main_bootstrap_alwaysfusion_rarecal": main_boot_af_rc,
        "main_bootstrap_vs_core_test_rarecal": main_boot_core_rc,
        "main_bootstrap_vs_core_test_valcal": main_boot_core_valcal,
        "main_bootstrap_vs_core_nite_t50": main_boot_nite_t50,
        "main_bootstrap_vs_core_nite_rarecal": main_boot_nite_rc,
        "table2_open_llms": table2,
        "tier3_ablations_seed123": ablations,
        "tier3_kl_multiseed": kl_multiseed,
        "tier4_mask30": mask30,
        "scaffold_full_baselines": scaf_full_baselines,
        "scaffold_core_baselines": scaf_core_baselines,
        "scaffold_proposed": scaf_proposed,
        "scaffold_bootstrap_routed_valcal": scaf_boot_routed_cal,
        "scaffold_bootstrap_core_valcal": scaf_boot_core,
        "rare_label_audit": rare_audit,
    }

    out_path = Path(os.environ.get("CHEMHAZARD_REPORT", ROOT / "dual_branch_metrics.json"))
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("=== NITE CONNECTIVITY-DISJOINT ===")
    for k in ["NITE_Disc_3seed_t50", "NITE_Disc_3seed_rarecal", "NITE_ConnectivityDisjoint_Disc_t50", "NITE_ConnectivityDisjoint_Disc_rarecal"]:
        v = main_proposed[k]
        print(f"  {k:40s}: MiF1={v['micro_f1']:5.2f}  MaF1={v['macro_f1']:5.2f}  AUROC={v['macro_auroc']:5.2f}  AUPRC={v['macro_auprc']:5.2f}  cells={v['scored_cells']}")

    print("\n=== STRICT SAMPLE-LEVEL ROUTING (MAIN TEST FULL) ===")
    for k in ["ChemHazard_LLM_routed_rarecal", "ChemHazard_LLM_routed_valcal", "AlwaysFusion_rarecal"]:
        v = main_proposed[k]
        print(f"  {k:32s}: MiF1={v['micro_f1']:5.2f}  MaF1={v['macro_f1']:5.2f}  Sub={v['subset_acc']:5.2f}  AUROC={v['macro_auroc']:5.2f}  AUPRC={v['macro_auprc']:5.2f}  Brier={v['brier']:.4f}  ECE={v['ece10']:.4f}")
    print("\n--- Paired Bootstrap (2,000 resamples): Strict Sample-Routed ChemHazard-LLM (RareCal) vs All 8 Baselines ---")
    for bname, b in main_boot_routed_rc.items():
        print(f"  vs {bname:18s}: dMi={b['dMicro']:+.2f} {b['dMicro_ci95']}({b['dMicro_sig']}) | dMa={b['dMacro']:+.2f} {b['dMacro_ci95']}({b['dMacro_sig']})")

    print("\n=== STRICT SAMPLE-LEVEL ROUTING (SCAFFOLD TEST FULL) ===")
    for k in ["ChemHazard_LLM_routed_valcal", "ChemHazard_LLM_routed_rarecal", "AlwaysFusion_valcal"]:
        v = scaf_proposed[k]
        print(f"  {k:32s}: MiF1={v['micro_f1']:5.2f}  MaF1={v['macro_f1']:5.2f}  Sub={v['subset_acc']:5.2f}  AUROC={v['macro_auroc']:5.2f}  AUPRC={v['macro_auprc']:5.2f}")
    print("\n--- Paired Bootstrap (2,000 resamples): Strict Sample-Routed Scaffold ChemHazard-LLM (ValCal) vs All 8 Baselines ---")
    for bname, b in scaf_boot_routed_cal.items():
        print(f"  vs {bname:18s}: dMi={b['dMicro']:+.2f} {b['dMicro_ci95']}({b['dMicro_sig']}) | dMa={b['dMacro']:+.2f} {b['dMacro_ci95']}({b['dMacro_sig']})")

    print("\n--- Paired Bootstrap (2,000 resamples): NITE Disc-3seed (RareCal) vs 3 Core-Only Baselines ---")
    for bname, b in main_boot_nite_rc.items():
        print(f"  vs {bname:18s}: dMi={b['dMicro']:+.2f} {b['dMicro_ci95']}({b['dMicro_sig']}) | dMa={b['dMacro']:+.2f} {b['dMacro_ci95']}({b['dMacro_sig']})")

    if "Gen_3seed_core_t50" in main_proposed:
        print("\n=== PUBCHEM CORE-ONLY ROUTING ABLATION (TABLE S4A) ===")
        for k in ["Gen_3seed_core_t50", "AlwaysFusion_fixed_core", "AlwaysFusion_retuned_core", "Disc_3seed_core_rarecal"]:
            v = main_proposed[k]
            print(f"  {k:32s}: MiF1={v['micro_f1']:5.2f}  MaF1={v['macro_f1']:5.2f}")

    print(f"\nSaved evaluation JSON -> {out_path}")


if __name__ == "__main__":
    main()
