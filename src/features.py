"""Mashina narxi modeli uchun belgilar (feature) yaratish.

Bu klass pipeline ichida ishlatiladi, shuning uchun alohida modulda turadi:
saqlangan modelni (joblib) boshqa joyda yuklaganda ham shu kod topilishi kerak.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

REFERENCE_YEAR = 2026

CONDITION_SCORES = {"Needs repair": 0, "Average": 1, "Good": 2, "Excellent": 3, "New": 4}

RAW_COLUMNS = ["brand", "model", "year", "mileage_km", "engine_l", "fuel_type", "transmission",
               "body_type", "color", "condition", "owners", "region"]

NUMERIC_FEATURES = ["age", "mileage_km", "log_mileage", "mileage_per_year", "engine_l",
                    "owners", "condition_score"]
CATEGORICAL_FEATURES = ["brand", "brand_model", "fuel_type", "transmission", "body_type", "color", "region"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class CarFeatureBuilder(BaseEstimator, TransformerMixin):
    """Xom ustunlardan model uchun belgilar yasaydi.

    - age: mashina yoshi (yil o'rniga)
    - log_mileage, mileage_per_year: probegdan hosil qilingan belgilar
    - condition_score: holatni tartibli songa o'giradi (Needs repair=0 ... New=4)
    - brand_model: "Chevrolet Cobalt"; kam uchraydigan modellar "<brand> Other" ga birlashadi
    """

    def __init__(self, min_model_count=10):
        self.min_model_count = min_model_count

    def fit(self, X, y=None):
        brand_model = self._brand_model(X)
        counts = brand_model.value_counts()
        self.known_models_ = set(counts[counts >= self.min_model_count].index)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=X.index)
        age = (REFERENCE_YEAR - X["year"].astype(float)).clip(lower=0)
        mileage = X["mileage_km"].astype(float).clip(lower=0)

        out["age"] = age
        out["mileage_km"] = mileage
        out["log_mileage"] = np.log1p(mileage)
        out["mileage_per_year"] = mileage / (age + 1)
        out["engine_l"] = X["engine_l"].astype(float)
        out["owners"] = X["owners"].astype(float)
        out["condition_score"] = X["condition"].map(CONDITION_SCORES).fillna(2).astype(float)

        brand_model = self._brand_model(X)
        rare = ~brand_model.isin(self.known_models_)
        out["brand"] = X["brand"].astype(str)
        out["brand_model"] = brand_model.where(~rare, X["brand"].astype(str) + " Other")
        for col in ["fuel_type", "transmission", "body_type", "color", "condition", "region"]:
            out[col] = X[col].astype(str)
        return out[FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES)

    @staticmethod
    def _brand_model(X):
        return X["brand"].astype(str) + " " + X["model"].astype(str)
