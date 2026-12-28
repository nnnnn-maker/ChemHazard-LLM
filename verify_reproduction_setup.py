"""Check the paper workflow without downloading data or loading GPU libraries."""
import ast
from pathlib import Path

from run_dual_branch import JOBS
from validate_splits import CONFIG, require

BASE = Path(__file__).resolve().parent
FILES = """pipeline.py paper_protocol.json validate_splits.py
build_pubchem_coarse_labels.py build_pubchem_coarse_sft_dataset.py
build_pubchem_coarse_scaffold_sft_dataset.py prepare_dual_branch.py
external_validation/nite_japan_ghs/build_nite_external_testset.py
data_acquisition/pubchem_scraper.py data_acquisition/extended_scraper.py
data_acquisition/ghs_scraper.py data_acquisition/merge_dataset.py
train_gen_clean.py eval_gen_core_only.py eval_cid_ablation.py train_disc_clean.py rescore_chatglm_nocache.py
run_all_clean_sklearn_baselines.py train_chemprop_clean.py
train_graph_main.py train_graph_scaffold.py consolidate_all_clean_results.py
analyze_sensitivity_and_clusters.py splits/main_split_cids.csv
splits/scaffold_split_cids.csv splits/nite_ids.csv
results/main_and_scaffold_metrics.json results/sensitivity_and_cluster_audit.json
results/cid_ablation_summary.json
run_dual_branch.py README.md DATASET_SPLITS.md requirements.txt
requirements-core.txt requirements-chemprop.txt""".split()


def check():
    for name in FILES:
        path = BASE / name
        require(path.is_file(), f"Missing {name}")
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), name)
    require(len(CONFIG["files"]) == 8 and len(JOBS) == 30, "Incomplete protocol")
    for split in ("main", "scaf"):
        for branch in ("gen", "disc"):
            for seed in (123, 777, 2025):
                job = JOBS[f"{split}_{branch}_seed{seed}"]
                require(job[job.index("--seed") + 1] == str(seed), "Seed mismatch")
    for name, job in JOBS.items():
        require(job[0] in FILES and job[job.index("--run-name") + 1] == name, name)
        require(("--raw-train" in job) == name.startswith("t2_sft_"), name)
        require(("--zero-shot-only" in job) == name.startswith("t2_zs_"), name)
    print("Paper workflow structure and 30 job configurations verified.")


if __name__ == "__main__":
    check()
