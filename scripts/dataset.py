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

    for prefix in time_series_prefixes:
        columns_to_keep.append(f"{prefix}_t_0")

    X_train_selected = X_train[columns_to_keep]
    X_val_selected = X_val[columns_to_keep]
    X_test_storm_selected = X_test_storm[columns_to_keep]
    
    data = [('train', X_train_selected, y_train), ('validation', X_val_selected, y_val), ('test', X_test_storm_selected, y_test_storm)]
    
    data_loaders = [get_dataloader(args, name, X, y) for name, X, y in data]
    return data_loaders
    
    



class LazySequenceDataset(Dataset):
    def __init__(self, X_df, y_df, seq_length, convert_to_numpy=True, is_train=True):
        self.seq_length = seq_length
        self.is_train = is_train
        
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

            self.X_a_data = X_data[X_data['spacecraft'] == 'A'].drop(columns=['spacecraft'])
            self.X_b_data = X_data[X_data['spacecraft'] == 'B'].drop(columns=['spacecraft'])
            self.y_a_data = y_data[X_data['spacecraft'] == 'A']
            self.y_b_data = y_data[X_data['spacecraft'] == 'B']

            self.X_a_data = self.X_a_data.values.astype(np.float32)
            self.X_b_data = self.X_b_data.values.astype(np.float32)

            self.len_a = len(self.X_a_data)
            self.len_b = len(self.X_b_data)
            
            self.valid_seqs_a = max(0, self.len_a - self.seq_length)
            self.valid_seqs_b = max(0, self.len_b - self.seq_length)
            self.total_valid_seqs = self.valid_seqs_a + self.valid_seqs_b

            print(f"Probe A data length: {self.len_a}, Probe B data length: {self.len_b}")
            print(f"Valid sequences - A: {self.valid_seqs_a}, B: {self.valid_seqs_b}, Total: {self.total_valid_seqs}")
        else:
            raise Exception("non numpy dataset not allowed")
        
    def __len__(self):
        return self.total_valid_seqs
    
    def __getitem__(self, idx):
        if idx < self.valid_seqs_a:
            start = idx
            x = self.X_a_data[start:start + self.seq_length]
            y = self.y_a_data[start + self.seq_length]
        else:
            start = idx - self.valid_seqs_a
            x = self.X_b_data[start:start + self.seq_length]
            y = self.y_b_data[start + self.seq_length]
        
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

    dataset = LazySequenceDataset(X, y, SEQ_LENGTH, is_train=is_train)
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


def load_storm_evaluation_data(args: Config):
    print(f"Loading storm evaluation data for channel {args.channel} - {args.channel_name}")
    
    extract_dir = f"{args.data_dir}/{args.channel}"
    X_test = load_pickle(os.path.join(extract_dir, 'X_test_storm_norm.pkl'))
    y_test = load_pickle(os.path.join(extract_dir, 'y_test_storm.pkl'))
    
    positional_features = args.channel_data['positional_features']
    time_series_prefixes = args.channel_data['time_series_features']
    
    columns_to_keep = ['spacecraft']
    columns_to_keep.extend(positional_features)
    for prefix in time_series_prefixes:
        columns_to_keep.append(f"{prefix}_t_0")
    
    feature_columns = [c for c in columns_to_keep if c != 'spacecraft']
    
    X_selected = X_test[columns_to_keep].copy()
    
    if not isinstance(X_selected.index, pd.DatetimeIndex):
        raise ValueError("X_test must have a DatetimeIndex for storm period filtering")
    
    seq_len = args.seq_length
    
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
        
        if len(X_np) <= seq_len:
            print(f"  Warning: {spacecraft_name} has insufficient data for sequences")
            return None, None, None
        
        seqs = [X_np[i:i+seq_len] for i in range(len(X_np) - seq_len)]
        X_seq = np.stack(seqs)
        
        y_vals = y_sc.iloc[seq_len:].values.astype(np.float32)
        timestamps = X_sc.index[seq_len:]
        
        print(f"  {spacecraft_name}: {len(seqs)} sequences")
        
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
    
    storm_start = pd.Timestamp("2017-02-25")
    storm_end = pd.Timestamp("2017-03-25")
    
    if timestamps.tz is not None:
        storm_start = storm_start.tz_localize(timestamps.tz)
        storm_end = storm_end.tz_localize(timestamps.tz)
    
    storm_mask = (timestamps >= storm_start) & (timestamps <= storm_end)
    
    X_storm = X_sequences[storm_mask]
    y_storm = y_values[storm_mask]
    timestamps_storm = timestamps[storm_mask]
    
    print(f"Total sequences (with buffer): {len(X_sequences)}")
    print(f"Storm period sequences (2017-02-25 to 2017-03-25): {len(X_storm)}")
    
    return X_storm, y_storm, timestamps_storm