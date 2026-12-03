"""Diamond price prediction: 

Compares a median baseline, linear regression and tree ensembles, each fitted
on raw price and on log(price). Reports absolute AND relative error, evaluates
on both a random split and a stricter grouped split (to reduce the optimism
caused by near-duplicate stones), and writes metrics, figures and a JSON
summary to ./outputs.
"""
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL = ["cut", "color", "clarity"]
PRICE_BANDS = [0, 1000, 5000, 10000, np.inf]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_and_clean(path):
    """Return the cleaned frame and a log of what was removed."""
    raw = pd.read_csv(path)
    df = raw.drop_duplicates()
    log = {"raw": len(raw), "duplicates": len(raw) - len(df), "missing": int(raw.isna().sum().sum())}

    nonpositive = (df[["x", "y", "z"]] <= 0).any(axis=1)
    # Physically implausible sizes (e.g. y = 58.9 mm, z = 31.8 mm in this dataset).
    implausible = (df[["x", "y", "z"]] > 20).any(axis=1)
    log["invalid_dimensions"] = int(nonpositive.sum())
    log["implausible_dimensions"] = int((implausible & ~nonpositive).sum())

    df = df[~nonpositive & ~implausible].dropna().copy()
    log["clean"] = len(df)
    return df, log


def make_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def log_target(regressor):
    """Fit on log(price); predictions are mapped back to dollars (always > 0)."""
    return TransformedTargetRegressor(regressor, func=np.log, inverse_func=np.exp)


def build_models():
    forest = lambda: RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    boosting = lambda: HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.1, random_state=SEED
    )
    return {
        "Median baseline": DummyRegressor(strategy="median"),
        "Linear (raw price)": LinearRegression(),
        "Linear (log price)": log_target(LinearRegression()),
        "Random forest (raw price)": forest(),
        "Random forest (log price)": log_target(forest()),
        "Gradient boosting (log price)": log_target(boosting()),
    }


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    rel = np.abs(y_true - y_pred) / y_true
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
        "mape_pct": 100 * float(rel.mean()),
        "median_ape_pct": 100 * float(np.median(rel)),
        "negative_predictions": int((y_pred < 0).sum()),
    }


def evaluate(models, X_tr, y_tr, X_te, y_te, groups_tr=None):
    """Cross-validate on train, then fit on train and score once on test.

    The data is sorted by price, so CV folds must be shuffled (or grouped);
    plain contiguous folds would each cover a different price range.
    """
    if groups_tr is None:
        cv_splitter, cv_kwargs = KFold(3, shuffle=True, random_state=SEED), {}
    else:
        cv_splitter, cv_kwargs = GroupKFold(3), {"groups": groups_tr}
    metrics, preds = {}, {}
    for name, model in models.items():
        pipe = make_pipeline(make_preprocessor(), model)
        cv = -cross_val_score(pipe, X_tr, y_tr, cv=cv_splitter,
                              scoring="neg_mean_absolute_error", **cv_kwargs)
        pipe.fit(X_tr, y_tr)
        preds[name] = pipe.predict(X_te)
        metrics[name] = {
            "cv_mae": float(cv.mean()),
            "cv_sd": float(cv.std()),
            **regression_metrics(y_te.to_numpy(), preds[name]),
        }
    return metrics, preds


def bootstrap_mae_ci(y_true, y_pred, n=1000, seed=SEED):
    """95% bootstrap interval for test MAE."""
    rng = np.random.default_rng(seed)
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    means = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def error_bands(y_te, preds, names):
    """Mean absolute and median relative error per price band."""
    frame = pd.DataFrame({"actual": y_te.to_numpy()})
    frame["band"] = pd.cut(frame["actual"], PRICE_BANDS)
    cols = {"n": ("actual", "size")}
    for i, name in enumerate(names):
        frame[f"abs_{i}"] = np.abs(frame["actual"] - preds[name])
        frame[f"rel_{i}"] = 100 * frame[f"abs_{i}"] / frame["actual"]
        cols[f"{name} | MAE ($)"] = (f"abs_{i}", "mean")
        cols[f"{name} | median error (%)"] = (f"rel_{i}", "median")
    return frame.groupby("band", observed=True).agg(**cols)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def save_plots(X_tr, y_tr, y_te, pred, label):
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(OUT / name, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.hist(y_tr, bins=40)
    ax.set(xlabel="Price (USD)", ylabel="Training diamonds", title="Training price distribution")
    finish(fig, "distribution.png")

    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.scatter(X_tr["carat"], y_tr, s=3, alpha=0.15)
    ax.set(xlabel="Carat", ylabel="Price (USD)", title="Carat and price in training data")
    finish(fig, "carat.png")

    top = max(y_te.max(), pred.max())
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.scatter(y_te, pred, s=4, alpha=0.2)
    ax.plot([0, top], [0, top], "--")
    ax.set(xlabel="Actual price (USD)", ylabel="Predicted price (USD)",
           title=f"{label}: held-out predictions")
    finish(fig, "predictions.png")

    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.scatter(y_te, 100 * (pred - y_te) / y_te, s=4, alpha=0.2)
    ax.axhline(0, linestyle="--")
    ax.set(xlabel="Actual price (USD)", ylabel="Relative error (%)",
           title=f"{label}: relative error (positive = overpredicted)")
    finish(fig, "relative_error.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    df, cleaning = load_and_clean(HERE / "diamonds.csv")
    X, y = df[NUMERIC + CATEGORICAL], df["price"]
    models = build_models()

    # 1) Standard random split.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    random_metrics, _ = evaluate(models, X_tr, y_tr, X_te, y_te)

    # 2) Grouped split: stones sharing carat/cut/color/clarity stay on the same side,

    groups = df[["carat"] + CATEGORICAL].astype(str).agg("|".join, axis=1)
    tr_idx, te_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups)
    )
    X_group_tr, y_group_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_group_te, y_group_te = X.iloc[te_idx], y.iloc[te_idx]
    grouped_metrics, grouped_preds = evaluate(
        models, X_group_tr, y_group_tr, X_group_te, y_group_te,
        groups_tr=groups.iloc[tr_idx],
    )

    best = min(grouped_metrics, key=lambda name: grouped_metrics[name]["cv_mae"])
    names_for_bands = ["Linear (raw price)", "Linear (log price)", best]
    names_for_bands = list(dict.fromkeys(names_for_bands))
    best_pred = grouped_preds[best]
    bands = error_bands(y_group_te, grouped_preds, names_for_bands)

    save_plots(X_group_tr, y_group_tr, y_group_te, best_pred, f"{best}, grouped split")

    pd.DataFrame(random_metrics).T.to_csv(OUT / "metrics_random_split.csv")
    pd.DataFrame(grouped_metrics).T.to_csv(OUT / "metrics_grouped_split.csv")
    bands.to_csv(OUT / "error_bands.csv")

    summary = {
        "cleaning": cleaning,
        "train": len(X_tr),
        "test": len(X_te),
        "grouped_train": len(X_group_tr),
        "grouped_test": len(X_group_te),
        "median_price": float(y_tr.median()),
        "mean_price": float(y_tr.mean()),
        "carat_price_corr": float(X_tr["carat"].corr(y_tr)),
        "best_model": best,
        "best_model_selection": "Lowest grouped cross-validation MAE",
        "best_model_test_mae_95ci": bootstrap_mae_ci(y_group_te, best_pred),
        "random_split": random_metrics,
        "grouped_split": grouped_metrics,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("Cleaning:", cleaning)
    print("\nRandom split (test set):")
    print(pd.DataFrame(random_metrics).T.round(2))
    print("\nGrouped split (test set):")
    print(pd.DataFrame(grouped_metrics).T.round(2))
    print(f"\nSelected by grouped CV: {best}")
    print(f"Grouped test MAE 95% CI: {summary['best_model_test_mae_95ci']}")
    print("\nGrouped test error by price band:")
    print(bands.round(1))


if __name__ == "__main__":
    main()
