"""
Step 3 - Temporal split, model tuning and predictions.

Models (from the lectures): DecisionTreeClassifier, RandomForestClassifier.
Selection metric: precision on VALIDATION (as in Modules 3-4), because a buy
signal matters only when the model says "buy".
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from sklearn.tree import DecisionTreeClassifier

TARGET = "is_outperform_6m"


# ---------------------------------------------------------------------------
# Temporal split with an embargo
# ---------------------------------------------------------------------------
def add_split(monthly: pd.DataFrame, train_end: str, valid_end: str) -> pd.DataFrame:
    ym = monthly["ym"]
    monthly["split"] = np.where(ym <= pd.Period(train_end, "M"), "train",
                       np.where(ym <= pd.Period(valid_end, "M"), "validation", "test"))
    return monthly


def fit_mask(monthly, upto_split: str, embargo_months: int, train_end, valid_end):
    """
    Rows usable for fitting a model that will be evaluated on the NEXT split.

    A 6-month label starting less than 6 months before the next split overlaps
    that split's period, so those rows are dropped (embargo) to avoid leakage.
    """
    boundary = pd.Period(train_end if upto_split == "train" else valid_end, "M")
    allowed = ["train"] if upto_split == "train" else ["train", "validation"]
    return (monthly["split"].isin(allowed)
            & (monthly["ym"] <= boundary - embargo_months)
            & monthly[TARGET].notna())

def valid_feature_mask(monthly: pd.DataFrame, features) -> pd.Series:
    """True only for rows with complete, finite model features."""
    clean = monthly[features].replace([np.inf, -np.inf], np.nan)
    return clean.notna().all(axis=1)

def make_X(monthly: pd.DataFrame, features) -> pd.DataFrame:
    """Prepare model inputs without silently imputing missing values."""
    X = monthly[features].replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        raise ValueError(
            "make_X received missing or infinite feature values. "
            "Filter invalid rows with valid_feature_mask() first."
        )

    return X.astype("float32")

# ---------------------------------------------------------------------------
# Hyperparameter tuning on VALIDATION
# ---------------------------------------------------------------------------
def _make_model(kind: str, depth: int, seed: int):
    if kind == "DecisionTree":
        return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=seed)
    return RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=10,
                                  n_jobs=-1, random_state=seed)


def tune_models(monthly, features, cfg, threshold: float = 0.5,
                min_positive: int = 20):
    """
    Grid over model type x max_depth.
    Fit on TRAIN (with embargo), score on VALIDATION.
    Only rows with complete features and valid labels are used.
    """
    fit_rows = (
        fit_mask(monthly, "train", cfg.EMBARGO_MONTHS,
                 cfg.TRAIN_END, cfg.VALID_END)
        & monthly[TARGET].notna()
        & valid_feature_mask(monthly, features)
    )

    val_rows = (
        (monthly["split"] == "validation")
        & monthly[TARGET].notna()
        & valid_feature_mask(monthly, features)
    )

    X_fit = make_X(monthly.loc[fit_rows], features)
    y_fit = monthly.loc[fit_rows, TARGET].astype(int)

    X_val = make_X(monthly.loc[val_rows], features)
    y_val = monthly.loc[val_rows, TARGET].astype(int)

    if X_fit.empty or y_fit.nunique() < 2:
        raise ValueError(
            "Insufficient training data or only one target class "
            "after feature filtering."
        )

    if X_val.empty:
        raise ValueError(
            "No valid validation rows after feature filtering."
        )

    rows = []

    for kind in ["DecisionTree", "RandomForest"]:
        for depth in range(2, 9):
            model = _make_model(kind, depth, cfg.RANDOM_STATE)
            model.fit(X_fit, y_fit)

            pred = (
                model.predict_proba(X_val)[:, 1] >= threshold
            ).astype(int)

            n_pos = int(pred.sum())

            prec = (
                precision_score(y_val, pred, zero_division=0)
                if n_pos >= min_positive
                else np.nan
            )

            rows.append({
                "model": kind,
                "max_depth": depth,
                "val_precision": prec,
                "val_n_positive": n_pos
            })

    res = pd.DataFrame(rows).sort_values(
        "val_precision",
        ascending=False,
        na_position="last"
    )

    print(
        f"Base rate (validation): {y_val.mean():.3f}"
        f" | train rows {len(y_fit)}"
        f" | validation rows {len(y_val)}"
    )

    print(
        f"Rows excluded due to missing/invalid features:"
        f" train {((monthly['split'] == 'train') & monthly[TARGET].notna()).sum() - fit_rows.sum()},"
        f" validation {((monthly['split'] == 'validation') & monthly[TARGET].notna()).sum() - val_rows.sum()}"
    )

    return res.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Final model and predictions for every row (incl. the latest, unlabeled month)
# ---------------------------------------------------------------------------
def fit_final_and_predict(monthly, features, cfg,
                          kind: str, depth: int):
    """
    Fit the final model on eligible training/validation rows.
    Predict only rows with complete, finite features.
    Invalid rows retain NaN probabilities.
    """
    rows = (
        fit_mask(monthly, "validation", cfg.EMBARGO_MONTHS,
                 cfg.TRAIN_END, cfg.VALID_END)
        & monthly[TARGET].notna()
        & valid_feature_mask(monthly, features)
    )

    X_fit = make_X(monthly.loc[rows], features)
    y_fit = monthly.loc[rows, TARGET].astype(int)

    if X_fit.empty or y_fit.nunique() < 2:
        raise ValueError(
            "Insufficient final training data or only one target class."
        )

    model = _make_model(kind, depth, cfg.RANDOM_STATE)
    model.fit(X_fit, y_fit)

    monthly = monthly.copy()
    monthly["proba"] = np.nan

    prediction_rows = valid_feature_mask(monthly, features)

    if prediction_rows.any():
        X_predict = make_X(
            monthly.loc[prediction_rows],
            features
        )

        monthly.loc[prediction_rows, "proba"] = (
            model.predict_proba(X_predict)[:, 1]
        )

    print(
        f"Final training rows: {len(X_fit)}"
        f" | prediction rows: {prediction_rows.sum()}"
        f" | excluded prediction rows: {(~prediction_rows).sum()}"
    )

    return model, monthly


def test_report(monthly, thresholds=(0.5, 0.55, 0.6)) -> pd.DataFrame:
    """
    Precision and number of signals on TEST for several decision thresholds.

    n_months matters: all assets are compared with the SAME benchmark, so in a
    month when the benchmark does badly almost every asset "outperforms".
    Signals concentrated in a few months can show high precision by luck
    (observed in a synthetic-data smoke test: 0.80 precision on pure noise).
    """
    t = monthly[(monthly["split"] == "test") & monthly[TARGET].notna()]
    out = [{"threshold": "base rate", "n_signals": len(t), "n_months": t["ym"].nunique(),
            "precision": t[TARGET].mean()}]
    for thr in thresholds:
        sel = t[t["proba"] >= thr]
        out.append({"threshold": thr, "n_signals": len(sel), "n_months": sel["ym"].nunique(),
                    "precision": sel[TARGET].mean() if len(sel) else np.nan})
    return pd.DataFrame(out)


def feature_importance(model, features, top: int = 15) -> pd.Series:
    return pd.Series(model.feature_importances_, index=features).sort_values(ascending=False).head(top)
