"""Run the ChemHazard-LLM paper protocol. See README.md for input requirements."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from run_dual_branch import JOBS
from validate_splits import CONFIG, checksum, verify

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CHEMHAZARD_ROOT", "work")).expanduser().resolve()
SOURCES = ROOT / "sources"


def run(script, *args, runtime=None):
    cmd = [os.environ.get(runtime, sys.executable) if runtime else sys.executable,
           "-B", str(HERE / script), *map(str, args)]
    print("Running", script, *args, flush=True)
    subprocess.run(cmd, check=True, env=dict(os.environ, CHEMHAZARD_ROOT=str(ROOT)))


def collect():
    target = SOURCES / "pubchem"
    target.mkdir(parents=True, exist_ok=True)
    run("data_acquisition/pubchem_scraper.py", "--start", 1, "--end", 50000, "--output", target)
    for script in ("ghs_scraper", "extended_scraper"):
        run(f"data_acquisition/{script}.py", "--input", target / "compounds.csv", "--output", target)
    run("data_acquisition/merge_dataset.py", "--data_dir", target, "--output", "full_dataset.csv")


def build(args):
    raw = args.pubchem or SOURCES / "pubchem/full_dataset.csv"
    xlsx = args.nite or SOURCES / "list_nite_all_e.xlsx"
    if (ROOT / "data").exists() or (ROOT / "runs").exists():
        raise SystemExit("Use a fresh CHEMHAZARD_ROOT for a build, or select verify to reuse it.")
    inputs = {"pubchem": checksum(raw), "nite": checksum(xlsx)}
    SOURCES.mkdir(parents=True, exist_ok=True)
    csv = SOURCES / "coarse.csv"
    run("build_pubchem_coarse_labels.py", "--input", raw, "--output", csv,
        "--summary", SOURCES / "labels.json")
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        staging = Path(temp)
        for name, suffix in [("main", ""), ("scaffold", "scaffold_")]:
            extra = ["--split-method", "multilabel_stratified"] if name == "main" else []
            run(f"build_pubchem_coarse_{suffix}sft_dataset.py", "--input", csv,
                "--output-root", staging / name, "--seed", CONFIG["seed"],
                "--val-ratio", CONFIG["val_ratio"], "--test-ratio", CONFIG["test_ratio"],
                "--train-oversample-factor", CONFIG["repeat_factor"],
                "--train-oversample-labels", ",".join(CONFIG["repeat_labels"]), *extra)
        nite = SOURCES / "nite"
        run("external_validation/nite_japan_ghs/build_nite_external_testset.py",
            "--nite-xlsx", xlsx, "--project-reference-csv", csv, "--output-dir", nite,
            "--cache-dir", SOURCES / "cache")
        run("prepare_dual_branch.py", "--main", staging / "main", "--scaffold", staging / "scaffold",
            "--nite", nite / "nite_external_test_exact_inchikey_disjoint.jsonl")
    (SOURCES / "input_hashes.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")


def train():
    os.environ["CHEMHAZARD_DEFER_CHATGLM"] = "1"
    for job, (script, *flags) in JOBS.items():
        marker = ROOT / "runs" / job / "DONE.json"
        if "chatglm" in flags and marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("rescored_nocache"):
            continue
        legacy = any(key in flags for key in ("chemllm", "chatglm"))
        run(script, *flags, runtime="LEGACY_PYTHON" if legacy else "LLM_PYTHON")
        if "chatglm" in flags:
            mode = "zs" if "--zero-shot-only" in flags else "sft"
            run("rescore_chatglm_nocache.py", "--mode", mode, runtime="LEGACY_PYTHON")


def baselines():
    run("run_all_clean_sklearn_baselines.py")
    for script in ("train_chemprop_clean.py", "train_graph_main.py", "train_graph_scaffold.py"):
        run(script, runtime="CHEMPROP_PYTHON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "build", "verify", "train", "baselines", "evaluate", "all"])
    parser.add_argument("--pubchem", type=Path, help="Merged PubChem CSV")
    parser.add_argument("--nite", type=Path, help="NITE Japan-GHS classification spreadsheet")
    args = parser.parse_args()
    if args.stage == "collect":
        collect()
        return
    if args.stage in ("build", "all"):
        build(args)
    report = verify(ROOT)
    (ROOT / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.stage in ("all", "train"):
        train()
    if args.stage in ("all", "baselines"):
        baselines()
    if args.stage in ("all", "evaluate"):
        run("consolidate_all_clean_results.py")


if __name__ == "__main__":
    main()
