import os
import numpy as np
import pandas as pd
import torch
import random
from torch.utils.data import Dataset
from common.utils import load_pickle
from torch.utils.data import TensorDataset, DataLoader, Subset
from common.config import Config



def load_data(args: Config):
        
    print(f"Loading data for channel {args.channel} - {args.channel_name}")
    print(f"Data dir : {args.data_dir}/{args.channel}")
    extract_dir = f"{args.data_dir}/{args.channel}"
    X_train = load_pickle(os.path.join(extract_dir, 'X_train_norm.pkl'))
    y_train = load_pickle(os.path.join(extract_dir, 'y_train.pkl'))

    X_val = load_pickle(os.path.join(extract_dir, 'X_val_norm.pkl'))
    y_val = load_pickle(os.path.join(extract_dir, 'y_val.pkl'))

    X_test_storm = load_pickle(os.path.join(extract_dir, 'X_test_storm_norm.pkl'))
    y_test_storm = load_pickle(os.path.join(extract_dir, 'y_test_storm.pkl'))
    

    positional_features = args.channel_data['positional_features']
    time_series_prefixes = args.channel_data['time_series_features']
    
    columns_to_keep = ['spacecraft']

    columns_to_keep.extend(positional_features)

    columns_to_keep.extend(time_series_prefixes)
    columns_to_keep.extend(args.channel_data.get('gap_features', []))

    X_train_selected = X_train[columns_to_keep]
    X_val_selected = X_val[columns_to_keep]
    X_test_storm_selected = X_test_storm[columns_to_keep]
    
    data = [('train', X_train_selected, y_train), ('validation', X_val_selected, y_val), ('test', X_test_storm_selected, y_test_storm)]
    
    data_loaders = [get_dataloader(args, name, X, y) for name, X, y in data]
    return data_loaders
    
    



class LazySequenceDataset(Dataset):
    def __init__(self, X_df, y_df, seq_length, convert_to_numpy=True, is_train=True, sampling_minutes=5):
        self.seq_length = seq_length
        self.is_train = is_train
        if sampling_minutes < 5 or sampling_minutes % 5 != 0:
            raise ValueError("sampling_minutes must be a positive multiple of 5")
        self.sample_step = sampling_minutes // 5
        
        X_data = X_df
        y_data = y_df
        
        if convert_to_numpy:
            print("Converting to numpy arrays (one-time operation)...")
            
            
            print("data lengths:", len(X_data), len(y_data))
            if isinstance(y_df, pd.Series):
                y_data = y_df.values.astype(np.float32)
            else:
                y_data = y_df.astype(np.float32)
            
            self.use_numpy = True

            required_points = self.seq_length * self.sample_step
            self.blocks = []
            for spacecraft in ('A', 'B'):
                spacecraft_mask = X_data['spacecraft'] == spacecraft
                spacecraft_X = X_data.loc[spacecraft_mask].drop(columns=['spacecraft'])
                spacecraft_y = y_data[spacecraft_mask]
                block_X = spacecraft_X.to_numpy(np.float32)
                block_y = spacecraft_y.astype(np.float32)
                valid_starts = [
                    start_index
                    for start_index in range(max(0, len(block_X) - required_points))
                    if np.isfinite(block_y[start_index + required_points - self.sample_step])
                ]
                if valid_starts:
                    self.blocks.append((block_X, block_y, valid_starts))

            self.total_valid_seqs = sum(len(block[2]) for block in self.blocks)

            print(f"Valid blocks: {len(self.blocks)}, Total valid sequences: {self.total_valid_seqs}")
        else:
            raise Exception("non numpy dataset not allowed")
        
    def __len__(self):
        return self.total_valid_seqs
    
    def __getitem__(self, idx):
        for block_X, block_y, valid_starts in self.blocks:
            if idx < len(valid_starts):
                start = valid_starts[idx]
                end = start + self.seq_length * self.sample_step
                x = block_X[start:end:self.sample_step]
                y = block_y[end - self.sample_step]
                break
            idx -= len(valid_starts)
        
        return torch.from_numpy(x.copy()), torch.tensor(y, dtype=torch.float32)
    
def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
def get_dataloader(args: Config, name, X, y, create_sequence=True):
    print(f"Generating {name} data loader")
    SEQ_LENGTH = args.seq_length
    BATCH_SIZE = args.batch_size
    
    is_train = (name == 'train')

    if args.data_limit:
        X = X.iloc[:20000]
        y = y.iloc[:20000]

    sampling_minutes = args.channel_data.get('resolution_minutes', 5)
    dataset = LazySequenceDataset(X, y, SEQ_LENGTH, is_train=is_train, sampling_minutes=sampling_minutes)
    if not is_train and getattr(args, 'run_seed', None) is not None:
        total = len(dataset)
        indices = np.arange(total)
        rng = np.random.RandomState(args.run_seed)
        rng.shuffle(indices)
        dataset = Subset(dataset, indices)

    shuffle = is_train
    
    loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )
    return loader


def load_evaluation_data(args: Config, split, prediction_start, prediction_end):
    print(f"Loading {split} evaluation data for channel {args.channel} - {args.channel_name}")
    
    extract_dir = f"{args.data_dir}/{args.channel}"
    X_test = load_pickle(os.path.join(extract_dir, f'X_test_{split}_norm.pkl'))
    y_test = load_pickle(os.path.join(extract_dir, f'y_test_{split}.pkl'))
    
    positional_features = args.channel_data['positional_features']
    time_series_prefixes = args.channel_data['time_series_features']
    
    columns_to_keep = ['spacecraft']
    columns_to_keep.extend(positional_features)
    columns_to_keep.extend(time_series_prefixes)
    columns_to_keep.extend(args.channel_data.get('gap_features', []))
    
    feature_columns = [c for c in columns_to_keep if c != 'spacecraft']
    
    X_selected = X_test[columns_to_keep].copy()
    
    if not isinstance(X_selected.index, pd.DatetimeIndex):
        raise ValueError("X_test must have a DatetimeIndex for evaluation filtering")
    
    seq_len = args.seq_length
    sample_step = args.channel_data.get('resolution_minutes', 5) // 5
    
    mask_a = X_selected['spacecraft'] == 'A'
    mask_b = X_selected['spacecraft'] == 'B'
    
    X_a = X_selected[mask_a].copy()
    X_b = X_selected[mask_b].copy()
    y_a = y_test[mask_a].copy()
    y_b = y_test[mask_b].copy()
    
    print(f"Probe A data length: {len(X_a)}, Probe B data length: {len(X_b)}")
    print(f"Sequence length: {seq_len}")
    
    def process_spacecraft(X_sc, y_sc, spacecraft_name):
        X_np = X_sc[feature_columns].to_numpy(np.float32)
        y_np = y_sc.to_numpy(np.float32)
        timestamps_np = X_sc.index.to_numpy()
        
        required_points = seq_len * sample_step
        if len(X_np) <= required_points:
            print(f"  Warning: {spacecraft_name} has insufficient data for sequences")
            return None, None, None
        
        sequences = []
        targets = []
        target_timestamps = []
        if len(X_np) > required_points:
            target_offset = required_points - sample_step
            valid_targets = np.isfinite(y_np[target_offset:])
            for index in np.flatnonzero(valid_targets):
                sequences.append(X_np[index:index + required_points:sample_step])
            targets.extend(y_np[target_offset:][valid_targets])
            target_timestamps.extend(timestamps_np[target_offset:][valid_targets])

        if not sequences:
            print(f"  Warning: {spacecraft_name} has no valid continuous sequences")
            return None, None, None

        X_seq = np.stack(sequences)
        y_vals = np.asarray(targets, dtype=np.float32)
        timestamps = pd.DatetimeIndex(target_timestamps)

        print(f"  {spacecraft_name}: {len(sequences)} sequences")

        return X_seq, y_vals, timestamps
    
    X_seq_a, y_a_vals, ts_a = process_spacecraft(X_a, y_a, "Probe A")
    X_seq_b, y_b_vals, ts_b = process_spacecraft(X_b, y_b, "Probe B")
    
    all_X, all_y, all_ts = [], [], []
    
    if X_seq_a is not None:
        all_X.append(X_seq_a)
        all_y.append(y_a_vals)
        all_ts.append(ts_a)
    
    if X_seq_b is not None:
        all_X.append(X_seq_b)
        all_y.append(y_b_vals)
        all_ts.append(ts_b)
    
    if not all_X:
        raise ValueError("No valid sequences could be created from either spacecraft")
    
    X_sequences = np.concatenate(all_X, axis=0)
    y_values = np.concatenate(all_y, axis=0)
    timestamps = all_ts[0].append(all_ts[1]) if len(all_ts) > 1 else all_ts[0]
    
    evaluation_start = pd.Timestamp(prediction_start, tz="UTC")
    evaluation_end = pd.Timestamp(prediction_end, tz="UTC")
    
    if timestamps.tz is not None:
        evaluation_start = evaluation_start.tz_convert(timestamps.tz)
        evaluation_end = evaluation_end.tz_convert(timestamps.tz)
    
    evaluation_mask = (timestamps >= evaluation_start) & (timestamps <= evaluation_end)
    
    X_evaluation = X_sequences[evaluation_mask]
    y_evaluation = y_values[evaluation_mask]
    timestamps_evaluation = timestamps[evaluation_mask]
    
    print(f"Total sequences (with buffer): {len(X_sequences)}")
    print(f"{split} prediction sequences ({prediction_start} to {prediction_end}): {len(X_evaluation)}")
    
    return X_evaluation, y_evaluation, timestamps_evaluation


def load_storm_evaluation_data(args: Config):
    return load_evaluation_data(args, "storm", "2017-02-25", "2017-03-25 23:59:59")


def load_oos_evaluation_data(args: Config):
    return load_evaluation_data(args, "oos", "2018-04-01", "2019-03-31 23:59:59")