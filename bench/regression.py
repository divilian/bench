# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# regression.py -- regression models and hyperparam grids
from dataclasses import dataclass
from numbers import Number
from tqdm.auto import tqdm
from typing import Any

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline

from bench.data import make_preprocessor
from bench.util import fit_with_progress_bar


NUM_CV_FOLDS = 10

@dataclass(frozen=True)
class RegressionResult:
    model_name: str
    hyperparams: dict
    mean_mse: float
    mean_r2: float


def regress(
    model: BaseEstimator,
    X: np.ndarray,
    y: pl.Series,
    hyperparams: dict[str, Any],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any], BaseEstimator]:
    """
    Perform regression on the model passed (which, between you and me, is a
    pipeline with various stages) on the given data, once for each distinct
    value combination in hyperparams.

    Return the stats from the best (by MSE) regressor in that set, along with
    the hyperparams used and the estimator itself.
    """

    grid = GridSearchCV(
        model,
        param_grid=hyperparams,
        scoring=['neg_mean_squared_error', 'r2'],
        refit='neg_mean_squared_error',
        cv=NUM_CV_FOLDS,
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )
    fit_with_progress_bar(grid, X, y, label=label)
    best_results = {
        key: value[grid.best_index_]
        for key, value in grid.cv_results_.items()
    }
    return best_results, grid.best_params_, grid.best_estimator_


def benchmark_regression(
    X_train_val: pl.DataFrame,
    y_train_val: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    *,
    seed: int,
) -> list[RegressionResult]:
    """
    Given a labeled training data set with (possibly) both categorical and
    numeric columns, perform a variety of regression algorithms on it, and
    return the (unordered) list of results. Each result will be for the best
    hyperparamter settings (by CV MSE) for the corresponding algorithm.
    """

    if X_train_val.shape[0] < NUM_CV_FOLDS * 2:
        raise ValueError(
            f"Data set too small! Need at least {NUM_CV_FOLDS*2} rows, " +
            f"got {X_train_val.shape[0]}."
        )
    preprocessor = make_preprocessor(cat_cols, num_cols)

    # *Here is the list of regression algorithms and parameter settings.
    regressors = {
        LinearRegression(): {},
        Lasso(
            max_iter=int(1e6),
            tol=1e-5,
            selection='random',
            random_state=seed,
        ): {
            'model__alpha': np.logspace(-5, 0, 10),
        },
        Ridge(
            max_iter=int(1e5)
        ): {
            'model__alpha': np.logspace(-1, 5, 10)
        },
    }

    result_objs = []
    for regressor, hyperparams in regressors.items():
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('model', regressor),
        ])
        results = regress(
            pipe,
            X_train_val,
            y_train_val,
            hyperparams,
            label=type(regressor).__name__,
        )
        metrics = results[0]
        hypers = {
            k.replace('model__', ''): (
                float(np.round(v, 4)) if isinstance(v, Number) else v
            )
            for k, v in results[1].items()
        }
        result_objs.append(
            RegressionResult(
                model_name=type(regressor).__name__,            
                hyperparams=hypers,
                mean_mse=-metrics['mean_test_neg_mean_squared_error'],
                mean_r2=metrics['mean_test_r2'],
            )
        )
    return result_objs
