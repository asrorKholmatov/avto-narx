"""PyTorch neural network (entity embeddings + MLP) with a fully sklearn-compatible wrapper.

A classic approach for tabular data: each categorical column (brand, model, region, ...) gets
its own trainable embedding vector, numeric columns are standardized, and everything is
concatenated and fed into an MLP.

The wrapper exposes the sklearn `fit/predict` interface, so it is used with Pipeline,
TransformedTargetRegressor and joblib just like the other models.
"""
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn


class _TabularNet(nn.Module):
    def __init__(self, cardinalities, n_numeric, hidden=(256, 128, 64), dropout=0.15):
        super().__init__()
        # Embedding size depends on the number of categories (fast.ai rule of thumb), clipped to 2..32
        self.embeddings = nn.ModuleList(
            nn.Embedding(n, int(np.clip(round(1.6 * n ** 0.56), 2, 32))) for n in cardinalities
        )
        emb_dim = sum(e.embedding_dim for e in self.embeddings)
        self.emb_dropout = nn.Dropout(dropout / 2)

        layers, in_dim = [], emb_dim + n_numeric
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_num):
        emb = torch.cat([e(x_cat[:, i]) for i, e in enumerate(self.embeddings)], dim=1)
        return self.mlp(torch.cat([self.emb_dropout(emb), x_num], dim=1)).squeeze(1)


class TorchTabularRegressor(RegressorMixin, BaseEstimator):
    """Categorical columns (string dtype) are detected automatically; all others are treated as numeric."""

    def __init__(self, hidden=(256, 128, 64), dropout=0.15, lr=2e-3, weight_decay=1e-5,
                 batch_size=512, max_epochs=80, patience=10, val_fraction=0.1,
                 random_state=42, verbose=False):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.verbose = verbose

    # ---------- data -> tensors ----------
    def _encode(self, X):
        X = pd.DataFrame(X)
        cat = np.stack([
            X[c].astype(str).map(self.vocab_[c]).fillna(0).to_numpy(dtype=np.int64)  # 0 = unknown
            for c in self.cat_cols_
        ], axis=1)
        num = (X[self.num_cols_].to_numpy(dtype=np.float32) - self.num_mean_) / self.num_std_
        return torch.from_numpy(cat), torch.from_numpy(num.astype(np.float32))

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y, dtype=np.float32)
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        self.cat_cols_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]
        self.vocab_ = {c: {v: i + 1 for i, v in enumerate(sorted(X[c].astype(str).unique()))}
                       for c in self.cat_cols_}
        num = X[self.num_cols_].to_numpy(dtype=np.float32)
        self.num_mean_, self.num_std_ = num.mean(0), num.std(0) + 1e-6
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-6)

        x_cat, x_num = self._encode(X)
        y_t = torch.from_numpy((y - self.y_mean_) / self.y_std_)

        # Inner validation split for early stopping
        idx = rng.permutation(len(X))
        n_val = int(len(X) * self.val_fraction)
        val_idx, tr_idx = torch.from_numpy(idx[:n_val]), torch.from_numpy(idx[n_val:])

        self.net_ = _TabularNet([len(self.vocab_[c]) + 1 for c in self.cat_cols_],
                                len(self.num_cols_), self.hidden, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        loss_fn = nn.SmoothL1Loss(beta=0.5)  # Huber: more robust to noisy listing prices

        best_loss, best_state, bad_epochs = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.net_.train()
            perm = tr_idx[torch.randperm(len(tr_idx))]
            for start in range(0, len(perm), self.batch_size):
                b = perm[start:start + self.batch_size]
                if len(b) < 2:  # BatchNorm does not work with a single sample
                    continue
                opt.zero_grad()
                loss = loss_fn(self.net_(x_cat[b], x_num[b]), y_t[b])
                loss.backward()
                opt.step()

            self.net_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net_(x_cat[val_idx], x_num[val_idx]), y_t[val_idx]).item()
            sched.step(val_loss)
            self.history_.append(val_loss)
            if self.verbose:
                print(f"  epoch {epoch + 1:3d}  val_loss={val_loss:.4f}")

            if val_loss < best_loss - 1e-5:
                best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.net_.load_state_dict(best_state)
        self.net_.eval()
        self.n_epochs_ = len(self.history_)
        self.feature_names_in_ = np.array(X.columns)
        return self

    def predict(self, X):
        x_cat, x_num = self._encode(pd.DataFrame(X)[list(self.feature_names_in_)])
        self.net_.eval()
        with torch.no_grad():
            pred = torch.cat([self.net_(x_cat[i:i + 8192], x_num[i:i + 8192])
                              for i in range(0, len(x_cat), 8192)])
        return pred.numpy() * self.y_std_ + self.y_mean_
