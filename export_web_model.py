"""Export the trained model to a compact JSON file for the static web app (web/).

The web app runs the whole pipeline in the browser (web/model.js), so it can be hosted for free
on any static host (Netlify, GitHub Pages) with no Python server:

    CarFeatureBuilder -> TargetEncoder (brand, brand_model) -> XGBoost trees -> expm1

Run after train.py:
    .venv-ml/bin/python export_web_model.py          # writes web/model.json
    .venv-ml/bin/python export_web_model.py --check  # also checks a Python re-implementation
                                                     # of the exported format against the real model
"""
import argparse
import json
from pathlib import Path

import src  # noqa: F401  # loads xgboost first (src/__init__.py)
import joblib
import numpy as np
import pandas as pd

from src.features import CONDITION_SCORES, RAW_COLUMNS, REFERENCE_YEAR

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "web" / "model.json"


def _f32(x):
    """Shortest decimal that round-trips to the same float32 value."""
    return float(np.format_float_positional(np.float32(x), unique=True, trim="-"))


def export(model_path=ROOT / "models" / "best_model.joblib"):
    model = joblib.load(model_path)
    pipe = model.regressor_
    fb, xg = pipe.named_steps["features"], pipe.named_steps["model"]
    booster = xg.model_.get_booster()
    raw = json.loads(booster.save_raw("json"))["learner"]
    n_trees = xg.best_iteration_ + 1  # sklearn predict() stops at the best early-stopping iteration

    trees = []
    for t in raw["gradient_booster"]["model"]["trees"][:n_trees]:
        cats = {}
        for node, start, size in zip(t["categories_nodes"], t["categories_segments"], t["categories_sizes"]):
            cats[str(node)] = t["categories"][start:start + size]
        trees.append({
            "left": t["left_children"],
            "right": t["right_children"],
            "feature": t["split_indices"],
            # numeric split threshold, or the leaf value for leaves (NaN for categorical splits -> 0)
            "value": [0 if np.isnan(v) else _f32(v) for v in t["split_conditions"]],
            "default_left": t["default_left"],
            "cats": cats,
        })

    enc = xg.encoder_
    meta = json.loads((ROOT / "models" / "serving_meta.json").read_text())
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    return {
        "format": "avto-narx-xgb-v1",
        "reference_year": REFERENCE_YEAR,
        "condition_scores": CONDITION_SCORES,
        "raw_columns": RAW_COLUMNS,
        "known_models": sorted(fb.known_models_),
        "features": list(booster.feature_names),
        "categories": {c: list(xg.categories_[c]) for c in xg.cat_features_},
        "target_encoding": {
            col: dict(zip(map(str, enc.categories_[i]), map(float, enc.encodings_[i])))
            for i, col in enumerate(enc.feature_names_in_)
        },
        "target_mean": float(enc.target_mean_),
        "base_score": float(raw["learner_model_param"]["base_score"]),
        "trees": trees,
        "serving": {
            "model_name": metrics["best_model"],
            "trained_rows": meta["trained_rows"],
            "test_metrics": metrics["final_model_test_metrics"],
            "interval_ratio": meta["interval_ratio"],
            "categories": meta["categories"],
            "brand_models": meta["brand_models"],
        },
    }


def predict_exported(m, df):
    """Reference implementation of web/model.js in Python (used by --check)."""
    known = set(m["known_models"])
    out = []
    for _, r in df.iterrows():
        age = max(m["reference_year"] - float(r["year"]), 0.0)
        mileage = max(float(r["mileage_km"]), 0.0)
        bm = f'{r["brand"]} {r["model"]}'
        bm = bm if bm in known else f'{r["brand"]} Other'
        row = {
            "age": age, "mileage_km": mileage, "log_mileage": np.log1p(mileage),
            "mileage_per_year": mileage / (age + 1), "engine_l": float(r["engine_l"]),
            "owners": float(r["owners"]), "condition_score": float(m["condition_scores"].get(r["condition"], 2)),
            "brand": str(r["brand"]), "brand_model": bm,
        }
        for c in ["fuel_type", "transmission", "body_type", "color", "region"]:
            row[c] = str(r[c])
        for c, table in m["target_encoding"].items():
            row[f"{c}_te"] = table.get(row[c], m["target_mean"])
        x = []
        for f in m["features"]:
            v = row[f]
            if f in m["categories"]:
                cats = m["categories"][f]
                x.append(cats.index(v) if v in cats else None)
            else:
                x.append(np.float32(v))
        margin = np.float32(m["base_score"])
        for t in m["trees"]:
            i = 0
            while t["left"][i] != -1:
                v = x[t["feature"][i]]
                if v is None or (isinstance(v, np.floating) and np.isnan(v)):
                    go_left = bool(t["default_left"][i])
                elif str(i) in t["cats"]:
                    go_left = v not in t["cats"][str(i)]  # categories in the set go right
                else:
                    go_left = v < np.float32(t["value"][i])
                i = t["left"][i] if go_left else t["right"][i]
            margin += np.float32(t["value"][i])
        out.append(float(np.expm1(margin)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    m = export()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(m, separators=(",", ":"), allow_nan=False))
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB, {len(m['trees'])} trees)")

    if args.check:
        model = joblib.load(ROOT / "models" / "best_model.joblib")
        df = pd.read_csv(ROOT / "data" / "processed" / "olx_clean.csv").sample(2000, random_state=0)
        ref = model.predict(df[RAW_COLUMNS])
        got = predict_exported(m, df)
        rel = np.abs(got - ref) / ref
        print(f"Check on 2,000 rows: max relative difference {rel.max():.2e}, "
              f"max absolute ${np.abs(got - ref).max():.2f}")


if __name__ == "__main__":
    main()
