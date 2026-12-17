"""OLX car price prediction: train and compare 3 algorithms, then save the best one.

Models (all inside the same sklearn Pipeline, trained on log(price)):
  1. HistGradientBoosting  - sklearn gradient boosting (TargetEncoder + native categorical splits)
  2. XGBoost               - native categorical splits + TargetEncoder, early stopping (sklearn wrapper)
  3. PyTorch NN            - entity embeddings + MLP (sklearn wrapper)

Data split: train 70% / validation 15% / test 15%.
The best model is selected by validation MAE; the test set is used only for the final report.
The selected model is refit on train+validation and saved to models/best_model.joblib.

Hyperparameters were chosen with a short search on the validation set (see README).

Run:  .venv-ml/bin/python train.py
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost  # must be imported before torch (see src/__init__.py)
import torch
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_COLUMNS, CarFeatureBuilder
from src.models import XGBoostPriceRegressor
from src.nn_model import TorchTabularRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "olx_clean.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
TARGET = "price_usd"
SEED = 42

HIGH_CARD = ["brand", "brand_model"]                              # high cardinality -> TargetEncoder
LOW_CARD = [c for c in CATEGORICAL_FEATURES if c not in HIGH_CARD]  # low cardinality -> native categorical


def make_model(name):
    """Full pipeline per algorithm: raw columns -> features -> model, with a log-transformed target."""
    if name == "HistGradientBoosting":
        pre = ColumnTransformer([
            ("num", "passthrough", NUMERIC_FEATURES),
            ("te", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=SEED)), HIGH_CARD),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1), LOW_CARD),
        ])
        n_before = len(NUMERIC_FEATURES) + len(HIGH_CARD)
        cat_mask = [False] * n_before + [True] * len(LOW_CARD)
        reg = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=3000, max_leaf_nodes=127, min_samples_leaf=10,
            l2_regularization=1.0, categorical_features=cat_mask,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=SEED,
        )
        steps = [("features", CarFeatureBuilder()), ("pre", pre), ("model", reg)]
    elif name == "XGBoost":
        reg = XGBoostPriceRegressor(n_estimators=5000, learning_rate=0.03, max_depth=8,
                                    min_child_weight=5, reg_lambda=3.0, subsample=0.8,
                                    colsample_bytree=0.8, target_encode=tuple(HIGH_CARD),
                                    random_state=SEED)
        steps = [("features", CarFeatureBuilder()), ("model", reg)]
    elif name == "PyTorch NN":
        reg = TorchTabularRegressor(hidden=(256, 128, 64), dropout=0.15, lr=2e-3,
                                    batch_size=512, max_epochs=100, patience=12, random_state=SEED)
        steps = [("features", CarFeatureBuilder()), ("model", reg)]
    else:
        raise ValueError(name)
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p, inverse_func=np.expm1)


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "R2_log": float(r2_score(np.log1p(y_true), np.log1p(y_pred))),
        "MAPE_%": float(ape.mean() * 100),
        "MedAPE_%": float(np.median(ape) * 100),
        "within_10%": float((ape <= 0.10).mean() * 100),
        "within_20%": float((ape <= 0.20).mean() * 100),
    }


def plot_comparison(results, path):
    names = list(results)
    metrics = [("MAE", "MAE, USD (lower is better)"), ("MedAPE_%", "Median error, % (lower is better)"),
               ("R2", "R² (higher is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    best = min(names, key=lambda n: results[n]["val"]["MAE"])
    colors = ["#2a6fdb" if n == best else "#9bb7e8" for n in names]
    for ax, (m, title) in zip(axes, metrics):
        vals = [results[n]["test"][m] for n in names]
        ax.bar(names, vals, color=colors, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.3f}" if m == "R2" else f"{v:,.1f}" if "%" in m else f"${v:,.0f}",
                    ha="center", va="bottom", fontsize=10)
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Model comparison on the test set (dark blue = selected model)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pred_vs_actual(y_true, y_pred, name, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    ax.hexbin(y_true, y_pred, gridsize=60, xscale="log", yscale="log", cmap="Blues", mincnt=1, linewidths=0)
    lim = [max(300, min(y_true.min(), y_pred.min())), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, color="#e4572e", lw=1.5, label="perfect prediction")
    ax.set_xlabel("Actual price, USD (log)")
    ax.set_ylabel("Predicted price, USD (log)")
    ax.set_title(f"{name}: predicted vs actual price (test)", fontweight="bold")
    ax.legend()

    ax = axes[1]
    err = (y_pred - y_true) / y_true * 100
    ax.hist(np.clip(err, -100, 100), bins=80, color="#2a6fdb")
    ax.axvline(0, color="#e4572e", lw=1.5)
    ax.set_xlabel("Relative error, % = (predicted - actual) / actual; clipped at ±100%")
    ax.set_ylabel("Number of listings")
    ax.set_title(f"Error distribution — median |error| {np.median(np.abs(err)):.1f}%", fontweight="bold")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_serving_meta(model_name, final_model, X_trval, X_test, y_test):
    """Metadata for the API: allowed values, brand -> models list and prediction-interval factors.

    Interval: quantiles of the actual/predicted ratio of the final model on the test set (empirical, 80% and 50%).
    The test set was never used for training.
    """
    ratio = np.asarray(y_test) / final_model.predict(X_test)
    bm = X_trval.groupby(["brand", "model"]).size().reset_index(name="n")
    brand_models = {b: g.sort_values("n", ascending=False)["model"].astype(str).tolist()
                    for b, g in bm.groupby("brand")}
    cats = {c: X_trval[c].astype(str).value_counts().index.tolist()
            for c in ["brand", "fuel_type", "transmission", "body_type", "color", "condition", "region"]}
    return {
        "model_name": model_name,
        "categories": cats,
        "brand_models": brand_models,
        "numeric_ranges": {c: [float(X_trval[c].min()), float(X_trval[c].max())]
                           for c in ["year", "mileage_km", "engine_l", "owners"]},
        "interval_ratio": {"p10": float(np.quantile(ratio, 0.10)), "p90": float(np.quantile(ratio, 0.90)),
                           "p25": float(np.quantile(ratio, 0.25)), "p75": float(np.quantile(ratio, 0.75))},
        "trained_rows": int(len(X_trval)),
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # Intel Mac + Anaconda: XGBoost loads an old libomp and torch loads libiomp5; if both run
    # multi-threaded, torch deadlocks. One thread is enough (and stable) for a small MLP.
    torch.set_num_threads(1)

    df = pd.read_csv(DATA)
    X, y = df[RAW_COLUMNS], df[TARGET]
    X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.15, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.15 / 0.85,
                                                      random_state=SEED)
    print(f"Data: {len(df):,} rows  ->  train {len(X_train):,} / val {len(X_val):,} / test {len(X_test):,}\n")

    results, fitted = {}, {}
    test_preds = X_test[["brand", "model", "year", "mileage_km"]].copy()
    test_preds["y_true"] = y_test
    for name in ["HistGradientBoosting", "XGBoost", "PyTorch NN"]:
        print(f"=== {name} ===")
        t0 = time.time()
        model = make_model(name).fit(X_train, y_train)
        secs = time.time() - t0
        results[name] = {
            "train_seconds": round(secs, 1),
            "val": evaluate(y_val, model.predict(X_val)),
            "test": evaluate(y_test, model.predict(X_test)),
        }
        fitted[name] = model
        test_preds[name] = model.predict(X_test)
        est = model.regressor_.named_steps["model"]
        if hasattr(est, "history_"):  # PyTorch NN: validation loss per epoch
            results[name]["val_loss_history"] = [round(v, 5) for v in est.history_]
        if hasattr(est, "best_iteration_"):  # XGBoost: number of trees chosen by early stopping
            results[name]["best_iteration"] = est.best_iteration_
        v, t = results[name]["val"], results[name]["test"]
        print(f"  {secs:6.1f}s | val MAE ${v['MAE']:,.0f}  R² {v['R2']:.4f} | "
              f"test MAE ${t['MAE']:,.0f}  RMSE ${t['RMSE']:,.0f}  R² {t['R2']:.4f}  MedAPE {t['MedAPE_%']:.1f}%\n")

    table = pd.DataFrame({n: r["test"] for n, r in results.items()}).T
    print("Test results:\n", table.round(3).to_string(), "\n")

    test_preds.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    best_name = min(results, key=lambda n: results[n]["val"]["MAE"])
    print(f"Best model (by validation MAE): {best_name}")

    plot_comparison(results, REPORTS_DIR / "model_comparison.png")
    plot_pred_vs_actual(y_test.to_numpy(), fitted[best_name].predict(X_test), best_name,
                        REPORTS_DIR / "best_model_predictions.png")

    # Final model: refit on train + validation (the test set is never used for training)
    print("Refitting the best model on train+validation...")
    final = clone(make_model(best_name)).fit(X_trval, y_trval)
    final_test = evaluate(y_test, final.predict(X_test))
    print(f"  Final model, test: MAE ${final_test['MAE']:,.0f}  R² {final_test['R2']:.4f}  "
          f"MedAPE {final_test['MedAPE_%']:.1f}%")

    joblib.dump(final, MODELS_DIR / "best_model.joblib", compress=3)
    meta = {
        "best_model": best_name,
        "selection_metric": "validation MAE (USD)",
        "final_model_test_metrics": final_test,
        "results": results,
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test), "seed": SEED},
        "input_columns": RAW_COLUMNS,
        "versions": {"sklearn": sklearn.__version__, "torch": torch.__version__,
                     "xgboost": xgboost.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    serving = build_serving_meta(best_name, final, X_trval, X_test, y_test)
    (MODELS_DIR / "serving_meta.json").write_text(json.dumps(serving, indent=1, ensure_ascii=False))
    print("\nSaved: models/best_model.joblib\n       models/metrics.json\n       models/serving_meta.json")


if __name__ == "__main__":
    main()
