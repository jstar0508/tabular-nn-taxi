
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from dataset import add_time_features
from model import TabularRegressor


def main():
    base_dir = Path(__file__).resolve().parent.parent
    artifacts_dir = base_dir / "artifacts"
    data_path = base_dir / "data" / "synthetic_nyc_taxi.csv"

    checkpoint = torch.load(artifacts_dir / "best_model.pt", map_location="cpu")
    with open(artifacts_dir / "category_maps.json", "r", encoding="utf-8") as f:
        cat_maps = json.load(f)

    model = TabularRegressor(
        cardinalities=checkpoint["cardinalities"],
        n_num_features=checkpoint["n_num_features"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(data_path).head(5)
    df = add_time_features(df)

    cat_cols = checkpoint["cat_cols"]
    num_cols = checkpoint["num_cols"]

    X_cat = []
    for col in cat_cols:
        m = cat_maps[col]
        X_cat.append(df[col].astype(str).map(lambda x: m.get(x, 0)).tolist())

    X_cat = torch.tensor(list(zip(*X_cat)), dtype=torch.long)
    X_num = torch.tensor(df[num_cols].astype("float32").to_numpy(), dtype=torch.float32)

    with torch.no_grad():
        preds = model(X_cat, X_num).squeeze(1).numpy()

    for i, pred in enumerate(preds):
        print(f"row={i}, predicted_total_amount={pred:.2f}, actual={df.iloc[i]['total_amount']:.2f}")


if __name__ == "__main__":
    main()
