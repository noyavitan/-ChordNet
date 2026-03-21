#!/usr/bin/env python3
"""
Chord Classification Pipeline

Usage:
  python3.11 run.py              # train + export + test
  python3.11 run.py --test-only  # skip training, run real-time test
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent


def ensure_venv():
    venv_dir = SCRIPT_DIR / ".venv"
    if hasattr(sys, 'prefix') and str(venv_dir) in sys.prefix:
        return

    python_bin = None
    for candidate in ["python3.11", "python3"]:
        try:
            result = subprocess.run([candidate, "--version"], capture_output=True, text=True)
            if result.returncode == 0:
                python_bin = candidate
                break
        except FileNotFoundError:
            continue

    if python_bin is None:
        print("Error: Python 3.11+ not found.")
        sys.exit(1)

    if not venv_dir.exists():
        print(f"Creating virtual environment with {python_bin}...")
        subprocess.check_call([python_bin, "-m", "venv", str(venv_dir)])

    pip_path = venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / "pip"
    python_path = venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / "python"

    print("Installing dependencies...")
    subprocess.check_call([str(pip_path), "install", "--upgrade", "pip", "-q"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.check_call([str(pip_path), "install", "-r",
                           str(SCRIPT_DIR / "requirements.txt"), "-q"])
    print("Relaunching in virtual environment...\n")
    os.execv(str(python_path), [str(python_path), __file__] + sys.argv[1:])


def main():
    ensure_venv()

    parser = argparse.ArgumentParser(description="Chord Classification Pipeline")
    parser.add_argument("--test-only", action="store_true", help="Skip training, test only")
    args = parser.parse_args()

    import torch
    from synth_generator import generate_missing_synthetic_data
    from data_loader import prepare_data
    from model import ChordNet, print_model_summary
    from train import train_model
    from export import export_onnx
    from realtime_test import run_realtime_test

    print(f"\n{'='*70}")
    print(f"  CHORD CLASSIFICATION PIPELINE")
    print(f"{'='*70}\n")

    if args.test_only:
        run_realtime_test()
        return

    print("[1/5] Checking synthetic data...")
    generate_missing_synthetic_data()

    print("[2/5] Loading and preparing data...")
    train_loader, test_loader, class_names, label_to_idx, class_weights, n_classes, feat_dim = prepare_data()

    print("[3/5] Creating model...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = ChordNet(n_classes, feat_dim)
    print_model_summary(model, feat_dim)

    print("[4/5] Training...")
    model = train_model(model, train_loader, test_loader, class_weights, n_classes, device)

    print("[5/5] Exporting to ONNX...")
    model = model.cpu()
    export_onnx(model, class_names, label_to_idx, feat_dim)

    print("\nPipeline complete!")
    answer = input("Run real-time chord detection? [Y/n]: ").strip().lower()
    if answer != 'n':
        run_realtime_test()
    else:
        print("Done. Model saved in models/ directory.")


if __name__ == "__main__":
    main()
