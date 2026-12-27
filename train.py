from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "posted_rate"
CATEGORICAL = ["pickup", "delivery", "equipment", "route", "route_pair"]
MODEL_PARAMS = {
    "depth": 6,
    "learning_rate": 0.05,
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "l2_leaf_reg": 5.0,
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 4,
}


def engineer_features(frame: pd.DataFrame, city_coords: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """Create leakage-safe model features from the supplied load attributes."""
    # Explicitly exclude both the identifier and target. The target is only used
    # by fit/evaluation and must never be part of the inference feature matrix.
    x = frame.drop(columns=["load_id", TARGET, "predicted_rate"], errors="ignore").copy()
    # December scenario rows intentionally contain only the fixed operational
    # inputs; create absent optional predictors as missing rather than inventing them.
    for column in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        if column not in x.columns:
            x[column] = np.nan
    # Market index and quote signal are intentionally excluded: the supplied
    # December scoring scenario does not provide either field. This avoids
    # train/serve feature skew and unsupported future-value imputation.
    x = x.drop(columns=["market_index", "quote_signal"], errors="ignore")
    if city_coords is not None:
        for side, city_col in [("pickup", "pickup"), ("delivery", "delivery")]:
            for axis, suffix in [("lat", "lat"), ("lon", "lon")]:
                col = f"{side}_{axis}"
                mapped = x[city_col].map({k: v[0 if axis == "lat" else 1] for k, v in city_coords.items()})
                x[col] = x[col].fillna(mapped)
    if x[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any().any():
        raise ValueError("Missing coordinates could not be resolved from the training city lookup")
    dates = pd.to_datetime(x.pop("date"), errors="coerce")
    if dates.isna().any():
        raise ValueError("Invalid or missing dates found in input data")

    x["year"] = dates.dt.year.astype("int16")
    x["month"] = dates.dt.month.astype("int8")
    x["day"] = dates.dt.day.astype("int8")
    x["dayofweek"] = dates.dt.dayofweek.astype("int8")
    x["dayofyear"] = dates.dt.dayofyear.astype("int16")
    x["weekofyear"] = dates.dt.isocalendar().week.astype("int16")
    x["is_weekend"] = (dates.dt.dayofweek >= 5).astype("int8")
    x["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
    x["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
    x["weekday_sin"] = np.sin(2 * np.pi * dates.dt.dayofweek / 7)
    x["weekday_cos"] = np.cos(2 * np.pi * dates.dt.dayofweek / 7)

    x["route"] = x["pickup"].astype(str) + "__" + x["delivery"].astype(str)
    x["route_pair"] = x.apply(
        lambda row: "__".join(sorted([str(row["pickup"]), str(row["delivery"])])),
        axis=1,
    )

    # Great-circle distance is a useful consistency/geography feature alongside
    # the provided operational distance (which may represent road miles).
    lat1 = np.radians(x["pickup_lat"].astype(float))
    lat2 = np.radians(x["delivery_lat"].astype(float))
    delta_lat = lat2 - lat1
    delta_lon = np.radians(x["delivery_lon"].astype(float) - x["pickup_lon"].astype(float))
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    x["geo_distance_km"] = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    x["distance_per_geo"] = x["distance"] / (x["geo_distance_km"] + 1.0)

    # Keep missing values for CatBoost's native numerical handling and expose
    # explicit indicators so missingness can carry signal if appropriate.
    x["weight_missing"] = x["weight"].isna().astype("int8")
    for column in CATEGORICAL:
        x[column] = x[column].fillna("__MISSING__").astype(str)
    # Keep feature ordering identical across training, validation, and the
    # December scenario, whose input file does not contain coordinate columns.
    base_order = [
        "pickup", "delivery", "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon", "distance", "equipment", "weight",
    ]
    remaining = [column for column in x.columns if column not in base_order]
    return x[base_order + remaining]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "wape_pct": float(np.abs(y_true - y_pred).sum() / np.abs(y_true).sum() * 100),
    }


def temporal_backtest(train: pd.DataFrame, features: pd.DataFrame) -> list[dict]:
    """Walk-forward validation; each fold trains strictly before its validation window."""
    dates = pd.to_datetime(train["date"])
    folds = [
        ("2025-07-01", "2025-09-01", "Jan-Jun train / Jul-Aug validate"),
        ("2025-09-01", "2025-11-01", "Jan-Aug train / Sep-Oct validate"),
    ]
    results = []
    for start, end, label in folds:
        train_mask = dates < start
        valid_mask = (dates >= start) & (dates < end)
        if not train_mask.any() or not valid_mask.any():
            raise ValueError(f"Temporal fold is empty: {label}")
        model = CatBoostRegressor(iterations=350, **MODEL_PARAMS)
        model.fit(
            features.loc[train_mask],
            train.loc[train_mask, TARGET],
            cat_features=CATEGORICAL,
            eval_set=(features.loc[valid_mask], train.loc[valid_mask, TARGET]),
            early_stopping_rounds=60,
            verbose=False,
        )
        predictions = model.predict(features.loc[valid_mask])
        metrics = regression_metrics(train.loc[valid_mask, TARGET].to_numpy(), predictions)
        results.append({
            "fold": label,
            "train_rows": int(train_mask.sum()),
            "validation_rows": int(valid_mask.sum()),
            "best_iteration": int(model.best_iteration_),
            **metrics,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and score the freight-rate model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--final-iterations", type=int, default=330)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.data_dir / "train_test.csv")
    validation = pd.read_csv(args.data_dir / "validation.csv")
    template = pd.read_csv(args.data_dir / "validation_predictions_template.csv")
    december = pd.read_csv(args.data_dir / "december_chart_inputs.csv")

    required = {"load_id", "date", TARGET, *CATEGORICAL[:3], "distance", "weight"}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")
    if train[TARGET].isna().any() or (train[TARGET] <= 0).any():
        raise ValueError("Training target must be present and strictly positive")
    if template["load_id"].duplicated().any() or validation["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values found")
    if set(template.load_id.astype(str)) != set(validation.load_id.astype(str)):
        raise ValueError("Template IDs do not exactly match validation IDs")

    print(f"Loaded {len(train):,} labelled rows and {len(validation):,} scoring rows", flush=True)
    # Build a deterministic city-to-coordinate lookup from labelled data.
    city_coords: dict[str, tuple[float, float]] = {}
    for city, lat_col, lon_col in [("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")]:
        for row in train[[city, lat_col, lon_col]].drop_duplicates().itertuples(index=False, name=None):
            name, lat, lon = row
            if name in city_coords and not np.allclose(city_coords[name], (lat, lon), atol=1e-4):
                raise ValueError(f"Conflicting coordinates for city: {name}")
            city_coords[name] = (float(lat), float(lon))
    features = engineer_features(train, city_coords)
    print(f"Engineered {features.shape[1]} leakage-safe features", flush=True)
    backtest = temporal_backtest(train, features)
    print("Completed chronological backtests", flush=True)
    (args.output_dir / "validation_metrics.json").write_text(json.dumps(backtest, indent=2))

    final_model = CatBoostRegressor(iterations=args.final_iterations, **MODEL_PARAMS)
    print("Fitting final model", flush=True)
    final_model.fit(features, train[TARGET], cat_features=CATEGORICAL, verbose=False)
    print("Final model fitted", flush=True)
    validation_features = engineer_features(validation, city_coords)
    validation_predictions = np.maximum(final_model.predict(Pool(validation_features, cat_features=CATEGORICAL)), 1.0)

    output = template[["load_id"]].copy()
    prediction_map = pd.Series(validation_predictions, index=validation.load_id.astype(str))
    output["predicted_rate"] = output.load_id.astype(str).map(prediction_map)
    if output.predicted_rate.isna().any() or len(output) != 12_000:
        raise ValueError("Final predictions are incomplete or have an unexpected row count")
    submission_path = Path(__file__).resolve().parent / "validation_predictions.csv"
    output.to_csv(submission_path, index=False, float_format="%.2f")

    december_features = engineer_features(december, city_coords)
    december["predicted_rate"] = np.maximum(final_model.predict(Pool(december_features, cat_features=CATEGORICAL)), 1.0)
    december_output_path = args.output_dir / "december_predictions.csv"
    december.to_csv(december_output_path, index=False, float_format="%.2f")

    final_model.save_model(args.output_dir / "freight_rate_catboost.cbm")
    importance = pd.DataFrame({
        "feature": features.columns,
        "importance": final_model.get_feature_importance(),
    }).sort_values("importance", ascending=False)
    importance.to_csv(args.output_dir / "feature_importance.csv", index=False)

    print("Temporal validation:")
    print(json.dumps(backtest, indent=2))
    print(f"Saved {len(output):,} validation predictions to {submission_path}")
    print(f"Saved 31 December predictions to {december_output_path}")


if __name__ == "__main__":
    main()
