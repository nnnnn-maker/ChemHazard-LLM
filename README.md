# ChemHazard-LLM

Dual-branch multilabel chemical hazard classification. Start with [pipeline.py](pipeline.py).
The paper protocol combines two Mistral branches, a fixed PubChem partition, a separate
scaffold partition and a masked NITE external test. All data and model artifacts stay local.

## 1. Environment

Use Python 3.10 or 3.11 on Linux. Install the analysis dependencies with
`python -m pip install -r requirements.txt`. GPU training requires compatible CUDA,
PyTorch, Transformers, PEFT, Accelerate and bitsandbytes packages. Use separate
environments for Chemprop 2.3 (Python 3.11, see requirements-chemprop.txt) and the
custom ChatGLM and ChemLLM implementations (Transformers 4.37.2 with compatible
PEFT, PyTorch and Accelerate). These are dependency lists, not environment locks.

Run from the repository root. Set the following variables to absolute paths.
Each interpreter defaults to the active Python if its variable is unset.

```bash
export CHEMHAZARD_ROOT=/path/to/empty-workspace
export LLM_PYTHON=/path/to/llm/bin/python
export LEGACY_PYTHON=/path/to/custom-models/bin/python
export CHEMPROP_PYTHON=/path/to/chemprop/bin/python
```

Place the base models in `$CHEMHAZARD_ROOT/Model/`. Directory names are local
aliases used in the experiments. The recovered Mistral tokenizer lacked a chat template and the scoring code falls back to plain role prompts in that case. Check local checkpoint identities and tokenizer configuration before running. Only use trusted model files.

| Local subdirectory | Model |
|---|---|
| Mistral-7B-v0.1 | Mistral-7B-Instruct-v0.1 |
| Qwen-7B-Chat | Qwen2.5-7B-Instruct |
| gemma-2-9b-it | Gemma-2-9B-it |
| chatglm3-6b | ChatGLM3-6B |
| ChemLLM-7B-Chat | ChemLLM-7B-Chat |

## 2. Data and partitions

Use a merged [PubChem](https://pubchem.ncbi.nlm.nih.gov/) CSV and the English
classification spreadsheet from [NITE Japan-GHS](https://www.chem-info.nite.go.jp/chem/english/ghs/ghs_nite_download_e.html).
To collect a new snapshot of CIDs 1 through 50000, run `python pipeline.py collect`.
This makes network requests and writes `sources/pubchem/full_dataset.csv`. Supply the
NITE workbook separately. The NITE builder resolves identifiers via PubChem and
caches responses in `sources/cache/`. Use the matching cache for an offline replay.

```bash
python pipeline.py build --pubchem /path/to/full_dataset.csv --nite /path/to/list_nite_all_e.xlsx
python pipeline.py verify
```

The published code does not include third-party rows, ID lists, cached responses,
weights or predictions. Source databases change. A fresh collection may differ from
the paper. In that case verification stops before training. See
[DATASET_SPLITS.md](DATASET_SPLITS.md) for counts, reference hashes and checks.
Use a separate work directory for each snapshot.

## 3. Train, predict and evaluate

For a new work directory, the following command runs all stages from the source
files, including validation. Run either this command or the staged workflow.

```bash
python pipeline.py all --pubchem /path/to/full_dataset.csv --nite /path/to/list_nite_all_e.xlsx
```

After a successful build, use these commands instead to run the stages separately.

```bash
python pipeline.py train
python pipeline.py baselines
python pipeline.py evaluate
```

- **Train** runs the 30 configurations in `run_dual_branch.py`, including
  three training seeds (123, 777, 2025), five zero-shot and five task-adapted
  controls, signal masking, discriminative ablations and scaffold runs.
  The controls use the original 9244 training compounds for task adaptation.
  ChatGLM predictions use a separate no-cache scorer. Run
  `python run_dual_branch.py` to list job names. To run a single job use, for
  example, `python run_dual_branch.py main_gen_seed123` in the matching environment. For individual ChatGLM jobs also run
  `python rescore_chatglm_nocache.py --mode sft` or `--mode zs` as appropriate.
  Main-split generative runs also score core-only PubChem test records (`test_core_probs.jsonl`) for the Table S4A routing ablation; saved `main_gen_seed{123,777,2025}` adapters can be scored separately with `python eval_gen_core_only.py`.
- **Baselines** runs full and core scikit-learn controls, fingerprint-only RF,
  matched Chemprop and the graph-only controls for both partitions.
- **Evaluate** checks ID order and probabilities, averages each branch over seeds,
  and fits decision parameters on validation predictions. With a signal word, the
  model combines generative and discriminative scores. Without one it uses the
  discriminative score with core-view thresholds. RareCal tunes oxidizing and
  gas under pressure. The scaffold ValCal analysis requires at least five
  validation positives to tune a label. NITE scores exclude unannotated cells.
  Paired comparisons use 2000 compound-level bootstrap resamples.

Outputs include `validation.json`, `runs/`, `baselines_sklearn/` and
`dual_branch_metrics.json`. Keep the whole workspace for provenance. Completed
language model jobs use DONE markers. Running baselines again can replace outputs.
Do not reuse outputs across inputs, checkpoints or configurations.
