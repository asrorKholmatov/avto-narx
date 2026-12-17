"""Paper uchun grafiklar va raqamlar. train.py dan keyin ishga tushiriladi.

    .venv-ml/bin/python paper/make_figures.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # noqa: F401,E402  # xgboost birinchi yuklanadi
import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.features import RAW_COLUMNS  # noqa: E402

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MODELS = ["HistGradientBoosting", "XGBoost", "PyTorch NN"]
COLORS = {"HistGradientBoosting": "#9bb7e8", "XGBoost": "#2a6fdb", "PyTorch NN": "#e4a72e"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)


df = pd.read_csv(ROOT / "data" / "processed" / "olx_clean.csv")
metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
preds = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
numbers = {}

# 1. Narx taqsimoti
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
p = df.price_usd
ax[0].hist(p.clip(upper=p.quantile(0.99)), bins=70, color="#2a6fdb")
ax[0].axvline(p.median(), color="#e4572e", lw=1.5, label=f"median ${p.median():,.0f}")
ax[0].set_title("Narx, USD (99-persentilgacha)")
ax[0].legend()
ax[1].hist(np.log1p(p), bins=70, color="#2a6fdb")
ax[1].set_title("log(1 + narx)")
save(fig, "fig1_price_distribution.png")
numbers["data"] = {"rows": len(df), "brands": int(df.brand.nunique()), "models": int(df.groupby(["brand", "model"]).ngroups),
                   "median_price": float(p.median()), "mean_price": float(p.mean()),
                   "skew_raw": float(p.skew()), "skew_log": float(np.log1p(p).skew()),
                   "year_min": int(df.year.min()), "year_max": int(df.year.max()),
                   "top_brand": df.brand.value_counts().index[0],
                   "top_brand_share": float(df.brand.value_counts(normalize=True).iloc[0] * 100)}

# 2. Yil bo'yicha median narx
yearly = df[df.year >= 1990].groupby("year").price_usd.agg(["median", "size"])
fig, ax = plt.subplots(figsize=(9, 3.0))
ax.plot(yearly.index, yearly["median"], color="#2a6fdb", marker="o", ms=3)
ax.set_yscale("log")
ax.set_ylabel("Median narx, USD (log)")
ax.set_xlabel("Ishlab chiqarilgan yil")
ax.set_title("Yil bo'yicha median narx")
save(fig, "fig2_price_by_year.png")

# 3. Narx segmentlari bo'yicha xato
bins = [0, 3000, 6000, 10000, 15000, 25000, 50000, np.inf]
labels = ["<3k", "3–6k", "6–10k", "10–15k", "15–25k", "25–50k", "50k+"]
preds["segment"] = pd.cut(preds.y_true, bins=bins, labels=labels)
seg = {}
for m in MODELS:
    ape = (preds[m] - preds.y_true).abs() / preds.y_true * 100
    seg[m] = ape.groupby(preds.segment, observed=False).median()
seg = pd.DataFrame(seg)
counts = preds.segment.value_counts().reindex(labels)
fig, ax = plt.subplots(figsize=(9, 3.4))
w = 0.27
x = np.arange(len(labels))
for i, m in enumerate(MODELS):
    ax.bar(x + (i - 1) * w, seg[m], w, label=m, color=COLORS[m])
ax.set_xticks(x, [f"{l}\n(n={c:,})" for l, c in zip(labels, counts)])
ax.set_ylabel("Median |xato|, %")
ax.set_xlabel("Haqiqiy narx segmenti, USD")
ax.set_title("Narx segmentlari bo'yicha median nisbiy xato (test)")
ax.legend(frameon=False)
save(fig, "fig3_error_by_segment.png")
numbers["segments"] = {"median_ape": seg.round(2).to_dict(), "counts": counts.to_dict()}

# 4. Brendlar bo'yicha xato (XGBoost)
top = preds.brand.value_counts().head(12).index
ape = (preds.XGBoost - preds.y_true).abs() / preds.y_true * 100
by_brand = ape[preds.brand.isin(top)].groupby(preds.brand).median().sort_values()
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.barh(by_brand.index, by_brand.values, color="#2a6fdb")
for i, v in enumerate(by_brand.values):
    ax.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("Median |xato|, %")
ax.set_title("XGBoost: eng ko'p uchraydigan 12 brend bo'yicha median xato (test)")
save(fig, "fig4_error_by_brand.png")
numbers["brand_error"] = by_brand.round(2).to_dict()

# 5. Permutation importance (yakuniy model, test to'plami, xom ustunlar)
X, y = df[RAW_COLUMNS], df.price_usd
X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
final = joblib.load(ROOT / "models" / "best_model.joblib")
sub = X_test.sample(4000, random_state=0)
pi = permutation_importance(final, sub, y_test.loc[sub.index], scoring="neg_mean_absolute_error",
                            n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=RAW_COLUMNS).sort_values()
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(imp.index, imp.values, xerr=pd.Series(pi.importances_std, index=RAW_COLUMNS)[imp.index],
        color="#2a6fdb", ecolor="#555")
ax.set_xlabel("Ustun aralashtirilganda MAE o'sishi, USD")
ax.set_title("Permutation importance — yakuniy XGBoost modeli (test)")
save(fig, "fig5_permutation_importance.png")
numbers["permutation_importance_usd"] = imp.sort_values(ascending=False).round(1).to_dict()

# 6. PyTorch NN o'qish egri chizig'i
hist = metrics["results"]["PyTorch NN"].get("val_loss_history")
if hist:
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(range(1, len(hist) + 1), hist, color="#e4a72e", marker="o", ms=3)
    best = int(np.argmin(hist)) + 1
    ax.axvline(best, color="#555", ls="--", lw=1, label=f"eng yaxshi epoxa: {best}")
    ax.set_xlabel("Epoxa")
    ax.set_ylabel("Validation Huber loss")
    ax.set_title("PyTorch NN: early stopping")
    ax.legend(frameon=False)
    save(fig, "fig6_nn_learning_curve.png")
    numbers["nn_epochs"] = {"trained": len(hist), "best": best}
numbers["xgb_best_iteration"] = metrics["results"]["XGBoost"].get("best_iteration")

# train.py yaratgan grafiklarni paper papkasiga nusxalash (paper o'zi yetarli bo'lishi uchun)
for name in ["model_comparison.png", "best_model_predictions.png"]:
    shutil.copy(ROOT / "reports" / name, FIG / name)

(ROOT / "paper" / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False, default=str))
print(json.dumps(numbers, indent=1, ensure_ascii=False, default=str))
