
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from dataset import TabularTaxiDataset, prepare_data
from model import TabularRegressor


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x_cat, x_num, y in loader:
            x_cat = x_cat.to(device)
            x_num = x_num.to(device)
            preds = model(x_cat, x_num)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    y_pred = np.vstack(all_preds).reshape(-1)
    y_true = np.vstack(all_targets).reshape(-1)
    return regression_metrics(y_true, y_pred), y_true, y_pred


def train():
    base_dir = Path(__file__).resolve().parent.parent
    csv_path = base_dir / "data" / "synthetic_nyc_taxi.csv"
    artifacts_dir = base_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True, parents=True)

    prepared = prepare_data(str(csv_path))

    train_ds = TabularTaxiDataset(prepared.X_cat_train, prepared.X_num_train, prepared.y_train)
    val_ds = TabularTaxiDataset(prepared.X_cat_val, prepared.X_num_val, prepared.y_val)
    test_ds = TabularTaxiDataset(prepared.X_cat_test, prepared.X_num_test, prepared.y_test)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    cardinalities = [len(prepared.cat_maps[col]) for col in prepared.cat_cols]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularRegressor(
        cardinalities=cardinalities,
        n_num_features=len(prepared.num_cols),
        hidden_dims=(256, 128),
        dropout=0.2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    patience = 6
    patience_counter = 0
    num_epochs = 20

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        for x_cat, x_num, y in train_loader:
            x_cat = x_cat.to(device)
            x_num = x_num.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            preds = model(x_cat, x_num)
            loss = loss_fn(preds, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(y)

        train_loss = running_loss / len(train_ds)
        val_metrics, _, _ = evaluate_model(model, val_loader, device)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | "
            f"val_rmse={val_metrics['rmse']:.4f} | "
            f"val_r2={val_metrics['r2']:.4f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics, y_true, y_pred = evaluate_model(model, test_loader, device)
    print("\nNeural network test metrics:")
    print(json.dumps(test_metrics, indent=2))

    # Baseline: linear regression on one-hot-free simple representation
    X_train_baseline = np.hstack([prepared.X_cat_train.astype(np.float32), prepared.X_num_train])
    X_test_baseline = np.hstack([prepared.X_cat_test.astype(np.float32), prepared.X_num_test])

    baseline = LinearRegression()
    baseline.fit(X_train_baseline, prepared.y_train)
    baseline_pred = baseline.predict(X_test_baseline)
    baseline_metrics = regression_metrics(prepared.y_test, baseline_pred)

    print("\nLinear regression baseline test metrics:")
    print(json.dumps(baseline_metrics, indent=2))

    metrics = {
        "neural_network_test": test_metrics,
        "linear_regression_baseline_test": baseline_metrics,
        "n_train": int(len(prepared.y_train)),
        "n_val": int(len(prepared.y_val)),
        "n_test": int(len(prepared.y_test)),
        "cat_cols": prepared.cat_cols,
        "num_cols": prepared.num_cols,
    }

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cardinalities": cardinalities,
            "n_num_features": len(prepared.num_cols),
            "cat_cols": prepared.cat_cols,
            "num_cols": prepared.num_cols,
        },
        artifacts_dir / "best_model.pt",
    )

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(artifacts_dir / "category_maps.json", "w", encoding="utf-8") as f:
        json.dump(prepared.cat_maps, f, indent=2)

    print(f"\nSaved artifacts to: {artifacts_dir}")


if __name__ == "__main__":
    train()
