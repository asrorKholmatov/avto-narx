"""XGBoost uchun sklearn bilan to'liq mos o'ram.

- Kategorik ustunlar (matn turidagi) fit paytida avtomatik aniqlanadi va XGBoost'ning native
  kategorik split'i bilan ishlatiladi (`enable_categorical=True`).
- Ko'p qiymatli ustunlar (brand, brand_model) uchun qo'shimcha ravishda TargetEncoder belgisi
  qo'shiladi (5-fold cross-fitting, leakage'siz).
- Daraxtlar soni o'quv to'plamining ichki 10% qismida early stopping bilan tanlanadi.

Barcha parametrlar __init__ da aniq yozilgan, shuning uchun sklearn `clone()` va joblib bilan ishlaydi.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder


class XGBoostPriceRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_estimators=5000, learning_rate=0.03, max_depth=8, min_child_weight=5,
                 reg_lambda=3.0, subsample=0.8, colsample_bytree=0.8,
                 target_encode=("brand", "brand_model"), early_stopping_rounds=100,
                 val_fraction=0.1, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.target_encode = target_encode
        self.early_stopping_rounds = early_stopping_rounds
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prepare(self, X, y=None):
        X = pd.DataFrame(X)[list(self.feature_names_in_)].copy()
        te_cols = list(self.target_encode or [])
        if te_cols:
            if y is not None:  # fit: cross-fitting bilan kodlash
                self.encoder_ = TargetEncoder(target_type="continuous",
                                              cv=KFold(5, shuffle=True, random_state=self.random_state))
                encoded = self.encoder_.fit_transform(X[te_cols], y)
            else:
                encoded = self.encoder_.transform(X[te_cols])
            X[[f"{c}_te" for c in te_cols]] = encoded
        for c in self.cat_features_:
            vals = X[c].astype(str)
            vals = vals.where(vals.isin(self.categories_[c]))  # noma'lum qiymat -> NaN (XGBoost "missing")
            X[c] = pd.Categorical(vals, categories=self.categories_[c])
        return X

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y, dtype=float)
        self.feature_names_in_ = np.array(X.columns)
        self.cat_features_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.categories_ = {c: sorted(X[c].astype(str).unique()) for c in self.cat_features_}
        Xp = self._prepare(X, y)

        idx = np.random.default_rng(self.random_state).permutation(len(Xp))
        n_val = int(len(Xp) * self.val_fraction)
        val, tr = idx[:n_val], idx[n_val:]

        self.model_ = xgb.XGBRegressor(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, tree_method="hist",
            enable_categorical=True, max_cat_to_onehot=1,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.random_state, n_jobs=self.n_jobs,
        )
        self.model_.fit(Xp.iloc[tr], y[tr], eval_set=[(Xp.iloc[val], y[val])], verbose=False)
        self.best_iteration_ = int(self.model_.best_iteration)
        return self

    def predict(self, X):
        return self.model_.predict(self._prepare(X))

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_
