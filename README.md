# Tabular Neural Network Sample Project

This project gives you a **realistic synthetic dataset** and full PyTorch code for a **tabular neural network regression task**.

## Goal

Predict `total_amount` for taxi trips from structured table data.

## Dataset

File: `data/synthetic_nyc_taxi.csv`

Rows: about **60,000**

This is **synthetic data**, so you can test safely without downloading any external dataset.  
It is not toy-level data: it includes categorical columns, numerical columns, time-derived features, surcharges, tips, tolls, and realistic noise.

## Features used

Categorical:
- `vendor_id`
- `PULocationID`
- `DOLocationID`
- `rate_code`
- `payment_type`
- `pickup_borough`
- `dropoff_borough`

Numerical:
- `passenger_count`
- `trip_distance`
- `trip_duration_min`
- `shared_ride`
- `pickup_hour`
- `pickup_weekday`
- `pickup_month`
- `is_weekend`
- `is_rush_hour`
- `fare_amount`
- `tip_amount`
- `tolls_amount`
- `surcharge`
- `airport_fee`
- `improvement_surcharge`
- `congestion_surcharge`

Target:
- `total_amount`

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
python src/train.py
```

## Outputs

Training creates:
- `artifacts/best_model.pt`
- `artifacts/metrics.json`
- `artifacts/category_maps.json`

## Notes

- This is a **tabular neural network** with:
  - embeddings for categorical columns
  - batch normalization for numeric columns
  - MLP for regression
- It also trains a **Linear Regression baseline** for comparison.

## Recommended next upgrades

- replace the synthetic CSV with a real dataset later
- compare against XGBoost / LightGBM
- try TabTransformer / FT-Transformer
- add experiment tracking
