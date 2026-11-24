# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# regression.py -- regression models and hyperparam grids
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from bench.data import make_preprocessor


NUM_CV_FOLDS = 10

@dataclass(frozen=True)
class RegressionResult:
    model_name: str
    mean_mse: float
    mean_r2: float


def benchmark_regression(
    X_train_val: pl.DataFrame,
    y_train_val: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    *,
    seed: int,
) -> RegressionResult:
    if X_train_val.shape[0] < NUM_CV_FOLDS * 2:
        raise ValueError(
            f"Data set too small! Need at least {NUM_CV_FOLDS*2} rows, " +
            f"got {X_train_val.shape[0]}."
        )
    preprocessor = make_preprocessor(cat_cols, num_cols)
    lr = LinearRegression()
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', lr),
    ])
    cv_results = cross_validate(
        pipe,
        X_train_val,
        y_train_val,
        scoring=["neg_mean_squared_error", "r2"],
        cv=NUM_CV_FOLDS,
        n_jobs=-1,
        return_estimator=True,
    )
    return RegressionResult(
        model_name="Linear Regression",
        mean_mse=-cv_results['test_neg_mean_squared_error'].mean(),
        mean_r2=cv_results['test_r2'].mean(),
    )
