# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# classification.py -- classification models and hyperparam grids
from dataclasses import dataclass
from numbers import Number
from tqdm.auto import tqdm
from typing import Any, Protocol

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from bench.data import make_preprocessor
from bench.util import fit_with_progress_bar, model_progress_bars


NUM_CV_FOLDS = 10

@dataclass(frozen=True)
class ClassificationResult:
    model_name: str
    hyperparams: dict
    mean_f1_macro: float
    mean_accuracy: float
    vault_f1_macro: float | None = None
    vault_accuracy: float | None = None


# A classifier spec is a 2-tuple with a (possibly decorated) classifier model
# object, and a dict of hyperparameters.
ClassifierSpec = tuple[BaseEstimator, dict[str, Any]]

# A classifier factory is a function that returns a classifier spec.
class ClassifierFactory(Protocol):
    def __call__(
        self,
        cat_cols: list[str],
        num_cols: list[str],
        *,
        seed: int,
        min_train_rows: int,
    ) -> ClassifierSpec: ...


def make_classifiers(
    cat_cols: list[str],
    num_cols: list[str],
    *,
    seed: int,
    min_train_rows: int,
    algorithm_ids: set[str] | None = None,
) -> dict[str, tuple[BaseEstimator, dict[str, Any]]]:
    """
    Generate the classification algorithms and their hyperparameter settings.
    """
    return {
        algorithm_id: factory(
            cat_cols,
            num_cols,
            seed=seed,
            min_train_rows=min_train_rows,
        )
        for algorithm_id, (_, factory) in CLASSIFIER_FACTORIES.items()
        if algorithm_ids is None or algorithm_id in algorithm_ids
    }


def make_logistic_reg(cat_cols, num_cols, *, seed, **kwargs) -> ClassifierSpec:
    return (
        LogisticRegression(max_iter=1000, random_state=seed),
        {'model__C': np.logspace(-3, 2, 10)},
    )


def make_decision_tree(cat_cols, num_cols, *, seed, **kwargs) -> ClassifierSpec:
    return (
        DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
        {'model__ccp_alpha': [0.0, 0.0001, 0.001, 0.01, 0.05]},
    )


# *The master list of algorithms Bench will perform. (These can be
# enabled/disabled via command-line args.) 
CLASSIFIER_FACTORIES: dict[str, tuple[str, ClassifierFactory]] = {
    'log-reg': ('Logistic Regression', make_logistic_reg),
    'pruned-tree': ('Decision tree classifier with cost-complexity pruning', make_decision_tree),
}


def classify(
    model: BaseEstimator,
    X: pl.DataFrame,
    y: np.ndarray,
    hyperparams: dict[str, Any],
    label: str,
    *,
    bar: tqdm | None = None,
) -> tuple[dict[str, Any], dict[str, Any], BaseEstimator]:
    """
    Perform classification on the model passed (which, between you and me, is a
    pipeline with various stages) on the given data, once for each distinct
    value combination in hyperparams.

    Return the stats from the best (by macro F1) classifier in that set, along with
    the hyperparams used and the estimator itself.
    """
    grid = GridSearchCV(
        model,
        param_grid=hyperparams,
        scoring=['f1_macro', 'accuracy'],
        refit='f1_macro',
        cv=NUM_CV_FOLDS,
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )
    fit_with_progress_bar(grid, X, y, label=label, bar=bar)
    best_results = {
        key: value[grid.best_index_]
        for key, value in grid.cv_results_.items()
    }
    return best_results, grid.best_params_, grid.best_estimator_


def benchmark_classification(
    X_train_val: pl.DataFrame,
    y_train_val: np.ndarray,
    cat_cols: list[str],
    num_cols: list[str],
    *,
    seed: int,
    algorithm_ids: set[str] | None = None,
    quick: bool = False,
    vault: tuple[pl.DataFrame, np.ndarray] | None = None,
) -> list[ClassificationResult]:
    """
    Given a labeled training data set with (possibly) both categorical and
    numeric columns, perform a variety of classification algorithms on it, and
    return the (unordered) list of results. Each result will be for the best
    hyperparameter settings (by CV macro F1) for the corresponding algorithm.
    """

    classes, counts = np.unique(y_train_val, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two classes.")
    if counts.min() < NUM_CV_FOLDS:
        raise ValueError(
            f"{NUM_CV_FOLDS}-fold classification requires at least "
            f"{NUM_CV_FOLDS} training rows per class after the vault split. "
            f"Class {classes[counts.argmin()]!r} has {counts.min()}."
        )
    preprocessor = make_preprocessor(cat_cols, num_cols)

    n_rows = X_train_val.height
    largest_val_fold = (n_rows + NUM_CV_FOLDS - 1) // NUM_CV_FOLDS
    min_train_rows = n_rows - largest_val_fold
    classifiers = make_classifiers(
        cat_cols,
        num_cols,
        seed=seed,
        min_train_rows=min_train_rows,
        algorithm_ids=algorithm_ids,
    )
    if quick:
        classifiers = {
            algorithm_id: (
                classifier,
                {name: values[:1] for name, values in hyperparams.items()},
            )
            for algorithm_id, (classifier, hyperparams) in classifiers.items()
        }
    result_objs = []
    param_grids = (
        (algorithm_id, hyperparams)
        for algorithm_id, (_, hyperparams) in classifiers.items()
    )
    with model_progress_bars(param_grids, cv=NUM_CV_FOLDS) as bars:
        for algorithm_id, (classifier, hyperparams) in classifiers.items():
            pipe = Pipeline([
                ('preprocessor', preprocessor),
                ('model', classifier),
            ])
            results = classify(
                pipe,
                X_train_val,
                y_train_val,
                hyperparams,
                label=algorithm_id,
                bar=bars[algorithm_id],
            )
            vault_f1_macro = None
            vault_accuracy = None
            if vault is not None:
                X_vault, y_vault = vault
                predictions = results[2].predict(X_vault)
                vault_f1_macro = float(f1_score(
                    y_vault, predictions, labels=classes, average="macro",
                    zero_division=0,
                ))
                vault_accuracy = float(accuracy_score(y_vault, predictions))
            metrics = results[0]
            hypers = {
                k.removeprefix('model__').removeprefix('estimator__'): (
                    float(np.round(v, 4)) if isinstance(v, Number) else v
                )
                for k, v in results[1].items()
            }
            result_objs.append(
                ClassificationResult(
                    model_name=algorithm_id,
                    hyperparams=hypers,
                    mean_f1_macro=metrics['mean_test_f1_macro'],
                    mean_accuracy=metrics['mean_test_accuracy'],
                    vault_f1_macro=vault_f1_macro,
                    vault_accuracy=vault_accuracy,
                )
            )
    return result_objs
