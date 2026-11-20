import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config import CHANNEL_MAP
DEFAULT_INPUT = PROJECT_ROOT / "dataset" / "master_dataset.pkl"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "preprocessed"

POSITIONAL_FEATURES = [
    "ED_R_OP77Q_intxt",
    "ED_MLAT_OP77Q_intxt",
    "ED_MLT_OP77Q_intxt_sin",
    "ED_MLT_OP77Q_intxt_cos",
]

GAP_FEATURES = ["gap_minutes"]

CHANNELS = {
    3: ("54kev", "54keV", ["AE_INDEX", "flow_speed", "SYM_H", "Pressure"]),
    11: ("235kev", "235keV", ["AL_INDEX", "flow_speed", "SYM_H", "Pressure"]),
    14: ("597kev", "597keV", ["AL_INDEX", "SYM_H", "Pressure", "flow_speed"]),
    16: ("909kev", "909keV", ["AL_INDEX", "SYM_H", "Pressure", "flow_speed"]),
}

TRAIN_START = pd.Timestamp("2012-10-01", tz="UTC")
TRAIN_END = pd.Timestamp("2016-12-31 23:59:59", tz="UTC")
TRAIN_2_START = pd.Timestamp("2017-04-01", tz="UTC")
TRAIN_2_END = pd.Timestamp("2017-07-31 23:59:59", tz="UTC")
VAL_START = pd.Timestamp("2017-08-01", tz="UTC")
VAL_END = pd.Timestamp("2018-01-31 23:59:59", tz="UTC")
STORM_START = pd.Timestamp("2017-01-25", tz="UTC")
STORM_END = pd.Timestamp("2017-03-25 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2018-03-01", tz="UTC")
OOS_END = pd.Timestamp("2019-04-01 23:59:59", tz="UTC")

INTERPOLATION_COLUMNS = [
    "ED_R_OP77Q_intxt",
    "ED_MLAT_OP77Q_intxt",
    "ED_MLT_OP77Q_intxt_sin",
    "ED_MLT_OP77Q_intxt_cos",
    "AE_INDEX",
    "AL_INDEX",
    "SYM_H",
    "flow_speed",
    "Pressure",
]

def load_master_dataset(input_path):
    df = pd.read_pickle(input_path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got {type(df).__name__}")

    required = {
        "datetime", "spacecraft", "ED_R_OP77Q_intxt",
        "ED_MLAT_OP77Q_intxt", "ED_MLT_OP77Q_intxt",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Master dataset is missing columns: {missing}")

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="raise")
    radians = 2 * np.pi * df["ED_MLT_OP77Q_intxt"] / 24.0
    df["ED_MLT_OP77Q_intxt_sin"] = np.sin(radians)
    df["ED_MLT_OP77Q_intxt_cos"] = np.cos(radians)
    return df.set_index("datetime").sort_values(["spacecraft", "datetime"])


def interpolate_short_gaps(df, limit=2):
    if limit <= 0:
        return df

    parts = []
    columns = [column for column in INTERPOLATION_COLUMNS if column in df.columns]
    for spacecraft, group in df.groupby("spacecraft"):
        group = group.drop(columns=["spacecraft"]).sort_index()
        group = group.resample("5min").asfreq()
        group[columns] = group[columns].ffill(
            limit=limit, limit_area="inside"
        )
        group["spacecraft"] = spacecraft
        parts.append(group)

    return pd.concat(parts).sort_index()


def prepare_channel(df, channel, output_dir):
    channel_name, target_column, driver_columns = CHANNELS[channel]
    base_feature_columns = POSITIONAL_FEATURES + driver_columns
    required = base_feature_columns + [target_column, "spacecraft"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Channel {channel} is missing columns: {missing}")

    usable = df.dropna(subset=base_feature_columns + ["spacecraft"])

    resolution_min = CHANNEL_MAP[channel]["resolution_minutes"]
    sample_step = resolution_min // 5

    sc_parts = []
    for spacecraft, sc_group in usable.groupby("spacecraft"):
        sc_group = sc_group.sort_index().copy()
        timestamps = pd.Series(sc_group.index, index=sc_group.index)
        shifted_timestamps = timestamps.shift(sample_step)
        gap = (timestamps - shifted_timestamps).dt.total_seconds() / 60
        sc_group["gap_minutes"] = gap.fillna(float(resolution_min))
        sc_parts.append(sc_group)

    usable = pd.concat(sc_parts).sort_index()

    feature_columns = base_feature_columns + GAP_FEATURES
    features = usable[feature_columns].astype(np.float64)
    target = np.log10(usable[target_column] + 1)
    spacecraft = usable["spacecraft"]

    masks = {
        "train": ((features.index >= TRAIN_START) & (features.index <= TRAIN_END)) |
                 ((features.index >= TRAIN_2_START) & (features.index <= TRAIN_2_END)),
        "val": (features.index >= VAL_START) & (features.index <= VAL_END),
        "storm": (features.index >= STORM_START) & (features.index <= STORM_END),
        "oos": (features.index >= OOS_START) & (features.index <= OOS_END),
    }
    mean = features.loc[masks["train"]].mean()
    std = features.loc[masks["train"]].std().replace(0, 1)
    channel_dir = Path(output_dir) / str(channel)
    channel_dir.mkdir(parents=True, exist_ok=True)

    filenames = {
        "train": ("X_train_norm.pkl", "y_train.pkl"),
        "val": ("X_val_norm.pkl", "y_val.pkl"),
        "storm": ("X_test_storm_norm.pkl", "y_test_storm.pkl"),
        "oos": ("X_test_oos_norm.pkl", "y_test_oos.pkl"),
    }
    for split_name, mask in masks.items():
        normalized = (features.loc[mask] - mean) / std
        normalized["spacecraft"] = spacecraft.loc[mask]
        x_name, y_name = filenames[split_name]
        normalized.to_pickle(channel_dir / x_name)
        target.loc[mask].to_pickle(channel_dir / y_name)
        print(f"Channel {channel} {split_name}: {len(normalized):,} rows")

    norm_params = {"mean": mean, "std": std}
    pd.to_pickle(norm_params, channel_dir / "norm_params.pkl")

    print(f"Wrote {channel_name} files to {channel_dir}")


def preprocess(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT, channel=-1,
               interpolate_limit=2):
    df = load_master_dataset(input_path)
    df = interpolate_short_gaps(df, interpolate_limit)
    channels = CHANNELS if channel == -1 else {channel: CHANNELS[channel]}
    for channel_number in channels:
        prepare_channel(df, channel_number, output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare master_dataset.pkl for model training")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--channel", type=int, choices=[-1, *CHANNELS], default=-1)
    parser.add_argument(
        "--interpolate-limit",
        type=int,
        default=2,
        help="Maximum number of missing 5-minute samples to interpolate (default: 2)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess(args.input, args.output_dir, args.channel, args.interpolate_limit)