#!/usr/bin/env python3

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import argparse
import os
import numpy as np
import torch.nn as nn
from sklearn.metrics import r2_score
from tqdm import tqdm
from common.config import Config, load_config, get_model_class
from common.utils import load_checkpoint
from scripts.dataset import load_storm_evaluation_data


def test_model(checkpoint_path: str, epoch: int):
    config = load_config(checkpoint_path)
    config.checkpoint_dir = checkpoint_path
    
    print(f"Loading model configuration from {checkpoint_path}")
    print(f"Channel: {config.channel} ({config.channel_name})")
    print(f"Sequence length: {config.seq_length}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Device: {config.device}")
    print("-" * 50)
    
    print("Loading storm evaluation data...")
    X_storm, y_storm, timestamps = load_storm_evaluation_data(config)
    print(f"Storm test set size: {len(X_storm)} samples")
    print(f"Date range: {timestamps.min()} to {timestamps.max()}")
    print("-" * 50)
    
    input_size = X_storm.shape[2]
    ModelClass = get_model_class(config.channel)
    model = ModelClass(input_size, config.hidden_size).to(config.device)
    
    print(f"Loading checkpoint from epoch {epoch}...")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    model, optimizer = load_checkpoint(epoch, model, optimizer, config)
    model.eval()
    print("-" * 50)
    
    print("Evaluating on storm period...")
    batch_size = 256
    all_preds = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(X_storm), batch_size), desc="Inference"):
            batch_X = torch.from_numpy(X_storm[i:i+batch_size]).to(config.device)
            preds = model(batch_X)
            all_preds.append(preds.cpu().numpy().ravel())
    
    predictions = np.concatenate(all_preds)
    
    r2 = r2_score(y_storm, predictions)
    mse = np.mean((y_storm - predictions) ** 2)
    
    print("=" * 50)
    print("STORM PERIOD TEST RESULTS (2017-02-25 to 2017-03-25)")
    print("=" * 50)
    print(f"R² Score: {r2:.6f}")
    print(f"Test Loss (MSE): {mse:.6f}")
    print(f"RMSE: {np.sqrt(mse):.6f}")
    print("=" * 50)
    
    return r2, mse


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model on test set")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to checkpoint directory (e.g., 'checkpoints/54kev/05-01-2026_01-34-02')"
    )
    parser.add_argument(
        "--epoch",
        type=int,
        required=True,
        help="Epoch number of the checkpoint to load"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path not found: {args.checkpoint_path}")
    
    test_model(args.checkpoint_path, args.epoch)


if __name__ == "__main__":
    main()
