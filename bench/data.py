# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# data.py: loading CSVs, validating columns, preparing i.v.'s and d.v.'s
import re

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from bench.bench_types import Task


MAX_CATEGORICAL_LEVELS = 100


def separate_Xy(
    df: pl.DataFrame,
    dv_col_name: str,
) -> tuple[pl.DataFrame, np.ndarray]:
    """
    Given a DataFrame that has both features and the response, return a
    DataFrame with only the features, and a NumPy array with only the response.
    """
    X = df.drop(dv_col_name)
    y = df[dv_col_name].to_numpy()
    return X, y


def univariate_r2(feature: pl.Series, target: pl.Series) -> float | None:
    """Return in-sample R² on rows with valid values for both columns."""
    if not target.dtype.is_numeric():
        return None

    pairs = pl.DataFrame({
        "feature": feature,
        "target": target.cast(pl.Float64),
    }).drop_nulls().filter(pl.col("target").is_finite())
    if feature.dtype.is_numeric():
        pairs = pairs.with_columns(pl.col("feature").cast(pl.Float64))
        pairs = pairs.filter(pl.col("feature").is_finite())

    if pairs.height < 2 or pairs["target"].n_unique() < 2:
        return None
    if pairs["feature"].n_unique() == 1:
        return 0.0

    if feature.dtype.is_numeric():
        r = pairs.select(pl.corr("feature", "target")).item()
        return min(r ** 2, 1.0) if np.isfinite(r) else None

    predicted = pairs.select(pl.col("target").mean().over("feature")).to_series()
    score = r2_score(pairs["target"].to_numpy(), predicted.to_numpy())
    return float(score) if np.isfinite(score) else None


def univariate_macro_f1(feature: pl.Series, target: pl.Series) -> float | None:
    """Score one predictor with logistic regression on the same training rows."""
    pairs = pl.DataFrame({"feature": feature, "target": target}).drop_nulls()
    if feature.dtype.is_numeric():
        pairs = pairs.filter(pl.col("feature").is_finite())
    if pairs.height < 2 or pairs["target"].n_unique() < 2:
        return None

    X, y = separate_Xy(pairs, "target")
    model = Pipeline([
        ("preprocessor", make_preprocessor(*split_cat_num_cols(X))),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    predictions = model.fit(X, y).predict(X)
    return float(f1_score(y, predictions, average="macro"))


def split_cat_num_cols(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    """
    Return two lists of the column names of this DataFrame: the categorical
    ones, and the numeric ones, respectively.
    """
    return (
        # For now, categorical is anything not numeric, including Dates,
        #   Structs, Lists, etc.
        [c for c in df.columns if not df[c].dtype.is_numeric()],
        [c for c in df.columns if df[c].dtype.is_numeric()]
    )


def default_feature_omissions(features: pl.DataFrame) -> set[str]:
    """Identify ID-like and high-cardinality columns for the feature menu."""
    omissions = set()
    for column in features.get_columns():
        if re.search(
            r"(^|[_\s-])id($|[_\s-])", column.name, re.IGNORECASE
        ):
            omissions.add(column.name)
            continue
        if column.dtype.is_numeric():
            continue

        values = column.drop_nulls()
        distinct = values.n_unique()
        if distinct > 1 and distinct == len(values):
            omissions.add(column.name)
        elif distinct > MAX_CATEGORICAL_LEVELS:
            omissions.add(column.name)
    return omissions


def extract_vault(
    ivs: pl.DataFrame,
    dv: np.ndarray,
    task: Task, # needed to determine stratification
    vault_size: float = .2,
    random_state: int = 123,
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray]:
    """
    Given the i.v.'s and the d.v., extract 20% (or so) of the values into a
    "vault" test set that will never be looked at.
    """
    return train_test_split(
        ivs,
        dv,
        test_size=vault_size,
        stratify=dv if task == "classification" else None,
        random_state=random_state,
    )


def make_preprocessor(
    cat_names: list[str],
    num_names: list[str],
) -> ColumnTransformer:
    """
    Construct and return an unfitted pipeline stage to perform general
    preprocessing on the two types of input features.
    """
    cat_pipe = Pipeline([
        ('cat_imputer', SimpleImputer(strategy="most_frequent")),
        ('one_hot_encoder', OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([
        ('num_imputer', SimpleImputer(strategy="median")),
        ('scaler', StandardScaler()),
    ])
    return ColumnTransformer([
        ('categorical', cat_pipe, cat_names),
        ('numeric', num_pipe, num_names)
    ])
