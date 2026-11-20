#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from sklearn.metrics import r2_score
from tqdm import tqdm

from common.config import get_model_class, load_config
from common.utils import load_checkpoint
from scripts.dataset import load_oos_evaluation_data


def test_model(checkpoint_path, epoch):
    config = load_config(checkpoint_path)
    config.checkpoint_dir = checkpoint_path

    print(f"Channel: {config.channel} ({config.channel_name})")
    print(f"Sequence length: {config.seq_length}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Device: {config.device}")

    X_oos, y_oos, timestamps = load_oos_evaluation_data(config)
    print(f"OOS test set size: {len(X_oos)} samples")
    print(f"Date range: {timestamps.min()} to {timestamps.max()}")

    model = get_model_class(config.channel)(X_oos.shape[2], config.hidden_size).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    model, _ = load_checkpoint(epoch, model, optimizer, config)
    model.eval()

    predictions = []
    with torch.no_grad():
        for start in tqdm(range(0, len(X_oos), 256), desc="Inference"):
            batch = torch.from_numpy(X_oos[start:start + 256]).to(config.device)
            predictions.append(model(batch).cpu().numpy().ravel())

    predictions = np.concatenate(predictions)
    r2 = r2_score(y_oos, predictions)
    mse = np.mean((y_oos - predictions) ** 2)

    print("=" * 50)
    print("OUT-OF-SAMPLE TEST RESULTS (2018-04-01 to 2019-03-31)")
    print("=" * 50)
    print(f"R² Score: {r2:.6f}")
    print(f"Test Loss (MSE): {mse:.6f}")
    print(f"RMSE: {np.sqrt(mse):.6f}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the OOS test set")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path not found: {args.checkpoint_path}")
    test_model(args.checkpoint_path, args.epoch)


if __name__ == "__main__":
    main()