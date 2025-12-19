from __future__ import annotations
import argparse
from .config import load_config
from .utils.logging import setup_logger
from .pipeline import run

def main():
    p = argparse.ArgumentParser(description="Quantum Kernel Estimation + SVM (Qiskit) on real datasets")
    p.add_argument("--config", type=str, default="configs/pima.yaml", help="Path to YAML config")
    p.add_argument("--out-dir", type=str, default=None, help="Override output directory for logs/artifacts")
    args = p.parse_args()

    cfg = load_config(args.config)
    log_dir = args.out_dir or cfg.run.out_dir
    logger = setup_logger(out_dir=log_dir)
    run(cfg, logger)
