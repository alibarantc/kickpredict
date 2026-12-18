"""Train/test split, the leakage-free pipeline and evaluation helpers."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config


def modelling_rows(featured: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep matches where both teams have a full form window.

    Returns the eligible rows and how many rows were excluded and why.
    """
    in_scope = featured[featured["Season"].isin(config.TRAIN_SEASONS + config.TEST_SEASONS)]
    eligible = in_scope.dropna(subset=config.REQUIRED_FEATURES)
    info = {"in scope": len(in_scope), "eligible": len(eligible),
            "excluded (fewer than 5 earlier matches)": len(in_scope) - len(eligible)}
    return eligible, info


def split(eligible: pd.DataFrame):
    """Time-based split: earlier seasons train, the latest complete season tests."""
    train = eligible[eligible["Season"].isin(config.TRAIN_SEASONS)]
    test = eligible[eligible["Season"].isin(config.TEST_SEASONS)]
    return (train[config.FEATURES], test[config.FEATURES],
            train[config.TARGET], test[config.TARGET])


def make_pipeline(features=None, **rf_params) -> Pipeline:
    """One-hot encode the league, pass numeric form values through, then a forest.

    The encoder is fitted inside the pipeline, so it only sees the training
    rows. Numeric inputs stay in their original units: tree splits are not
    affected by scale.
    """
    features = features or config.FEATURES
    numeric = [f for f in features if f in config.NUMERIC_FEATURES]
    categorical = [f for f in features if f in config.CATEGORICAL_FEATURES]
    # Missing shots-on-target form is filled with the training median; the
    # imputer is fitted inside the pipeline, so it never sees the test season.
    transformers = [("num", SimpleImputer(strategy="median"), numeric)]
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    params = dict(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                  n_jobs=-1, random_state=config.RANDOM_STATE)
    params.update(rf_params)
    return Pipeline([
        ("prep", ColumnTransformer(transformers, verbose_feature_names_out=False)),
        ("classifier", RandomForestClassifier(**params)),
    ])


def evaluate(model: Pipeline, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    labels = config.CLASS_ORDER
    return {
        "accuracy": accuracy,
        "error_rate": 1 - accuracy,
        "baseline_accuracy": float((y_test == "H").mean()),
        "confusion": pd.DataFrame(
            confusion_matrix(y_test, pred, labels=labels),
            index=[f"true {config.CLASS_NAMES[c]}" for c in labels],
            columns=[f"pred {config.CLASS_NAMES[c]}" for c in labels]),
        "pred_share": pd.Series(pred).value_counts(normalize=True)
                       .reindex(labels, fill_value=0),
    }


def forest_importance(model: Pipeline) -> pd.DataFrame:
    """Impurity importances, with one-hot league columns summed back to 'Div'."""
    names = model.named_steps["prep"].get_feature_names_out()
    values = model.named_steps["classifier"].feature_importances_
    imp = pd.Series(values, index=names)
    grouped = imp.groupby(lambda n: "Div" if n.startswith("Div_") else n).sum()
    return (grouped.sort_values(ascending=False).rename("importance")
            .rename_axis("feature").reset_index())


def chi2_scores(X_train: pd.DataFrame, y_train) -> pd.DataFrame:
    """Chi-squared test of each non-negative numeric form value against FTR."""
    X = X_train[config.NUMERIC_FEATURES]
    X = X.fillna(X.median())  # chi2 cannot handle gaps; training medians only
    scores, p_values = chi2(X, y_train)
    return (pd.DataFrame({"feature": config.NUMERIC_FEATURES, "chi2": scores,
                          "p_value": p_values})
            .sort_values("chi2", ascending=False).reset_index(drop=True))
