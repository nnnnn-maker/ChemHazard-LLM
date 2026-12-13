"""List jobs or execute one named training or evaluation job."""
import argparse
from pathlib import Path
import subprocess
import sys

JOBS = {
    'main_disc_seed123': ['train_disc_clean.py', '--split', 'main', '--seed', '123', '--ablation', 'full', '--run-name', 'main_disc_seed123'],
    'main_disc_seed777': ['train_disc_clean.py', '--split', 'main', '--seed', '777', '--ablation', 'full', '--run-name', 'main_disc_seed777'],
    'main_disc_seed2025': ['train_disc_clean.py', '--split', 'main', '--seed', '2025', '--ablation', 'full', '--run-name', 'main_disc_seed2025'],
    'main_gen_seed123': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '123', '--run-name', 'main_gen_seed123'],
    'main_gen_seed777': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '777', '--run-name', 'main_gen_seed777'],
    'main_gen_seed2025': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '2025', '--run-name', 'main_gen_seed2025'],
    'scaf_disc_seed123': ['train_disc_clean.py', '--split', 'scaffold', '--seed', '123', '--ablation', 'full', '--run-name', 'scaf_disc_seed123'],
    'scaf_disc_seed777': ['train_disc_clean.py', '--split', 'scaffold', '--seed', '777', '--ablation', 'full', '--run-name', 'scaf_disc_seed777'],
    'scaf_disc_seed2025': ['train_disc_clean.py', '--split', 'scaffold', '--seed', '2025', '--ablation', 'full', '--run-name', 'scaf_disc_seed2025'],
    'scaf_gen_seed123': ['train_gen_clean.py', '--model', 'mistral', '--split', 'scaffold', '--seed', '123', '--run-name', 'scaf_gen_seed123'],
    'scaf_gen_seed777': ['train_gen_clean.py', '--model', 'mistral', '--split', 'scaffold', '--seed', '777', '--run-name', 'scaf_gen_seed777'],
    'scaf_gen_seed2025': ['train_gen_clean.py', '--model', 'mistral', '--split', 'scaffold', '--seed', '2025', '--run-name', 'scaf_gen_seed2025'],
    'abl_no_dualview_seed123': ['train_disc_clean.py', '--split', 'main', '--seed', '123', '--ablation', 'no_dualview', '--run-name', 'abl_no_dualview_seed123'],
    'abl_no_kl_seed123': ['train_disc_clean.py', '--split', 'main', '--seed', '123', '--ablation', 'no_kl', '--run-name', 'abl_no_kl_seed123'],
    'abl_bce_seed123': ['train_disc_clean.py', '--split', 'main', '--seed', '123', '--ablation', 'bce', '--run-name', 'abl_bce_seed123'],
    'abl_last_only_seed123': ['train_disc_clean.py', '--split', 'main', '--seed', '123', '--ablation', 'last_only', '--run-name', 'abl_last_only_seed123'],
    'abl_no_kl_seed777': ['train_disc_clean.py', '--split', 'main', '--seed', '777', '--ablation', 'no_kl', '--run-name', 'abl_no_kl_seed777'],
    'abl_no_kl_seed2025': ['train_disc_clean.py', '--split', 'main', '--seed', '2025', '--ablation', 'no_kl', '--run-name', 'abl_no_kl_seed2025'],
    'main_gen_mask30_seed777': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '777', '--mask-signal', '0.30', '--run-name', 'main_gen_mask30_seed777'],
    'main_gen_mask30_seed2025': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '2025', '--mask-signal', '0.30', '--run-name', 'main_gen_mask30_seed2025'],
    't2_sft_mistral': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '123', '--raw-train', '--run-name', 't2_sft_mistral'],
    't2_sft_qwen': ['train_gen_clean.py', '--model', 'qwen', '--split', 'main', '--seed', '123', '--raw-train', '--run-name', 't2_sft_qwen'],
    't2_sft_gemma': ['train_gen_clean.py', '--model', 'gemma', '--split', 'main', '--seed', '123', '--raw-train', '--batch-size', '4', '--grad-accum', '4', '--run-name', 't2_sft_gemma'],
    't2_sft_chatglm': ['train_gen_clean.py', '--model', 'chatglm', '--split', 'main', '--seed', '123', '--raw-train', '--batch-size', '4', '--grad-accum', '4', '--run-name', 't2_sft_chatglm'],
    't2_sft_chemllm': ['train_gen_clean.py', '--model', 'chemllm', '--split', 'main', '--seed', '123', '--raw-train', '--batch-size', '4', '--grad-accum', '4', '--run-name', 't2_sft_chemllm'],
    't2_zs_mistral': ['train_gen_clean.py', '--model', 'mistral', '--split', 'main', '--seed', '123', '--zero-shot-only', '--run-name', 't2_zs_mistral'],
    't2_zs_qwen': ['train_gen_clean.py', '--model', 'qwen', '--split', 'main', '--seed', '123', '--zero-shot-only', '--run-name', 't2_zs_qwen'],
    't2_zs_gemma': ['train_gen_clean.py', '--model', 'gemma', '--split', 'main', '--seed', '123', '--zero-shot-only', '--run-name', 't2_zs_gemma'],
    't2_zs_chatglm': ['train_gen_clean.py', '--model', 'chatglm', '--split', 'main', '--seed', '123', '--zero-shot-only', '--run-name', 't2_zs_chatglm'],
    't2_zs_chemllm': ['train_gen_clean.py', '--model', 'chemllm', '--split', 'main', '--seed', '123', '--zero-shot-only', '--run-name', 't2_zs_chemllm'],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", choices=JOBS)
    name = parser.parse_args().job
    if name is None:
        print("\n".join(JOBS))
    else:
        script, *args = JOBS[name]
        subprocess.run([sys.executable, str(Path(__file__).with_name(script)), *args], check=True)
