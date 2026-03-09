from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

@dataclass
class PreparedData:
    X_cat_train: np.ndarray
    X_num_train: np.ndarray
    y_train: np.ndarray
    X_cat_val: np.ndarray
    X_num_val: np.ndarray
    y_val: np.ndarray
    X_cat_test: np.ndarray
    X_num_test: np.ndarray
    y_test: np.ndarray
    cat_cols: List[str]
    num_cols: List[str]
    cat_maps: Dict[str, Dict[str, int]]
    numeric_means: Dict[str, float]
    numeric_stds: Dict[str, float]

class TabularTaxiDataset(Dataset):
    def __init__(self, X_cat: np.ndarray, X_num: np.ndarray, y: np.ndarray):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X_cat[idx], self.X_num[idx], self.y[idx]

def build_category_map(train_series: pd.Series) -> Dict[str, int]:
    values = sorted(train_series.astype(str).unique().tolist())
    mapping = {"__UNK__": 0}
    for i, v in enumerate(values, start=1):
        mapping[v] = i
    return mapping

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["pickup_datetime"])
    out["pickup_hour"] = dt.dt.hour
    out["pickup_weekday"] = dt.dt.weekday
    out["pickup_month"] = dt.dt.month
    out["is_weekend"] = (out["pickup_weekday"] >= 5).astype(int)
    out["is_rush_hour"] = (
        (out["pickup_weekday"] < 5)
        & (out["pickup_hour"].isin([7, 8, 9, 16, 17, 18, 19]))
    ).astype(int)
    return out

def encode_with_map(series: pd.Series, mapping: Dict[str, int]) -> np.ndarray:
    return series.astype(str).map(lambda x: mapping.get(x, 0)).to_numpy()

def prepare_data(
    csv_path: str,
    target_col: str = "total_amount",
    random_state: int = 42,
) -> PreparedData:
    df = pd.read_csv(csv_path)
    df = add_time_features(df)

    cat_cols = [
        "vendor_id",
        "PULocationID",
        "DOLocationID",
        "rate_code",
        "payment_type",
        "pickup_borough",
        "dropoff_borough",
    ]
    num_cols = [
        "passenger_count",
        "trip_distance",
        "trip_duration_min",
        "shared_ride",
        "pickup_hour",
        "pickup_weekday",
        "pickup_month",
        "is_weekend",
        "is_rush_hour",
        "fare_amount",
        "tip_amount",
        "tolls_amount",
        "surcharge",
        "airport_fee",
        "improvement_surcharge",
        "congestion_surcharge",
    ]

    # Train / val / test split: 70 / 15 / 15
    rng = np.random.default_rng(random_state)
    indices = np.arange(len(df))
    rng.shuffle(indices)

    n_total = len(df)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    cat_maps = {col: build_category_map(train_df[col]) for col in cat_cols}

    X_cat_train = np.column_stack([encode_with_map(train_df[col], cat_maps[col]) for col in cat_cols])
    X_cat_val = np.column_stack([encode_with_map(val_df[col], cat_maps[col]) for col in cat_cols])
    X_cat_test = np.column_stack([encode_with_map(test_df[col], cat_maps[col]) for col in cat_cols])

    train_num = train_df[num_cols].astype(np.float32).copy()
    val_num = val_df[num_cols].astype(np.float32).copy()
    test_num = test_df[num_cols].astype(np.float32).copy()

    means = train_num.mean().to_dict()
    stds = train_num.std().replace(0, 1.0).to_dict()

    for col in num_cols:
        train_num[col] = (train_num[col] - means[col]) / stds[col]
        val_num[col] = (val_num[col] - means[col]) / stds[col]
        test_num[col] = (test_num[col] - means[col]) / stds[col]

    y_train = train_df[target_col].to_numpy(dtype=np.float32)
    y_val = val_df[target_col].to_numpy(dtype=np.float32)
    y_test = test_df[target_col].to_numpy(dtype=np.float32)

    return PreparedData(
        X_cat_train=X_cat_train,
        X_num_train=train_num.to_numpy(dtype=np.float32),
        y_train=y_train,
        X_cat_val=X_cat_val,
        X_num_val=val_num.to_numpy(dtype=np.float32),
        y_val=y_val,
        X_cat_test=X_cat_test,
        X_num_test=test_num.to_numpy(dtype=np.float32),
        y_test=y_test,
        cat_cols=cat_cols,
        num_cols=num_cols,
        cat_maps=cat_maps,
        numeric_means=means,
        numeric_stds=stds,
    )
