# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# classification.py -- classification models and hyperparam grids
from dataclasses import dataclass
from numbers import Number
from tqdm.auto import tqdm
from typing import Any, Protocol

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from bench.data import make_preprocessor
from bench.forward_subset import ForwardSubsetBase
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


class ForwardSubsetClassifier(ClassifierMixin, ForwardSubsetBase):
    selection_scoring = 'f1_macro'

    @property
    def classes_(self):
        check_is_fitted(self, 'pipeline_')
        return self.pipeline_.classes_


def make_forward_subset_logistic_reg(
    cat_cols, num_cols, *, seed, **kwargs,
) -> ClassifierSpec:
    estimator, grid = make_logistic_reg(cat_cols, num_cols, seed=seed)
    n_predictors = len(cat_cols) + len(num_cols)
    return (
        ForwardSubsetClassifier(estimator, cat_cols, num_cols),
        {
            'model__subset_size': range(1, n_predictors + 1),
            'model__estimator__C': grid['model__C'],
        },
    )


class DTWithPathPruning(ClassifierMixin, BaseEstimator):
    """Choose a pruning alpha from the current training fold's path."""

    def __init__(self, *, min_samples_leaf=5, path_fraction=0.0, seed=None):
        self.min_samples_leaf = min_samples_leaf
        self.path_fraction = path_fraction
        self.seed = seed

    def fit(self, X, y):
        if not 0.0 <= self.path_fraction <= 1.0:
            raise ValueError("path_fraction must be between 0 and 1.")

        tree = DecisionTreeClassifier(
            min_samples_leaf=self.min_samples_leaf, random_state=self.seed,
        )
        alphas = np.unique(tree.cost_complexity_pruning_path(X, y).ccp_alphas)
        index = int(self.path_fraction * (len(alphas) - 1))
        self.ccp_alpha_ = float(alphas[index])
        self.tree_ = tree.set_params(ccp_alpha=self.ccp_alpha_).fit(X, y)
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict(X)


def make_decision_tree(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> ClassifierSpec:
    return (
        DTWithPathPruning(min_samples_leaf=5, seed=seed),
        {'model__path_fraction': np.linspace(0.0, 1.0, 20)},
    )


def make_bagged_trees(cat_cols, num_cols, *, seed, **kwargs) -> ClassifierSpec:
    return (
        BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=5),
            bootstrap=True,
            random_state=seed,
        ),
        {
            'model__n_estimators': range(40, 120, 20),
            'model__estimator__max_depth': range(1, 10),
        },
    )


def make_adaboosted_trees(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> ClassifierSpec:
    return (
        AdaBoostClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=50,
            random_state=seed,
        ),
        {
            'model__learning_rate': np.logspace(-2, 0, 10),
            'model__estimator__max_depth': range(1, 5),
        },
    )


def make_gradboosted_trees(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> ClassifierSpec:
    return (
        GradientBoostingClassifier(n_estimators=50, random_state=seed),
        {
            'model__learning_rate': np.logspace(-2, 0, 10),
            'model__max_depth': range(1, 5),
        },
    )


def make_pcc(
    cat_cols,
    num_cols,
    *,
    seed,
    min_train_rows,
    **kwargs,
) -> ClassifierSpec:
    """
    This already includes L2 regularization by default, since
    LogisticRegression gives us that.
    """
    n_predictors = len(cat_cols) + len(num_cols)
    max_components = min(max(1, n_predictors - 1), min_train_rows - 1)
    return (
        Pipeline([
            ('pca', PCA(random_state=seed)),
            ('logistic', LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        {
            'model__pca__n_components': range(1, max_components + 1),
            'model__logistic__C': np.logspace(-3, 2, 10),
        },
    )


def make_random_forest(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> ClassifierSpec:
    n_predictors = len(cat_cols) + len(num_cols)
    return (
        RandomForestClassifier(n_estimators=100, random_state=seed),
        {
            'model__max_depth': [5, 10, 20, 40, None],
            'model__max_features': list(range(5, n_predictors//2),
            ) + ['sqrt'],
        },
    )


def make_svm(cat_cols, num_cols, *, seed, **kwargs) -> ClassifierSpec:
    return (
        SVC(),
        {
            'model__kernel': ['linear', 'rbf', 'poly'],
            'model__C': np.logspace(-4, 2, 10),
        },
    )


def make_knn(
    cat_cols,
    num_cols,
    *,
    seed,
    min_train_rows: int,
    **kwargs,
) -> ClassifierSpec:
    return (
        KNeighborsClassifier(),
        {
            'model__n_neighbors': range(1, min(100, min_train_rows) + 1),
        },
    )


# *The master list of algorithms Bench will perform. (These can be
# enabled/disabled via command-line args.) 
CLASSIFIER_FACTORIES: dict[str, tuple[str, ClassifierFactory]] = {
    'log-reg': ('Logistic Regression', make_logistic_reg),
    'subset-log-reg': (
        'Logistic Regression with forward subset selection',
        make_forward_subset_logistic_reg,
    ),
    'pruned-tree': (
        'Decision tree classifier with cost-complexity pruning',
        make_decision_tree,
    ),
    'bagged-trees': ('Bagged decision trees', make_bagged_trees),
    'adaboosted-trees': ('AdaBoosted decision trees', make_adaboosted_trees),
    'gradboosted-trees': (
        'Gradient-boosted decision trees',
        make_gradboosted_trees,
    ),
    'PCC-ridge': (
        'Principal components classification (with ridge reg)',
        make_pcc,
    ),
    'RF': ('Random Forest', make_random_forest),
    'SVM': ('Support Vector Classification', make_svm),
    'kNN': ('k-nearest-neighbors', make_knn),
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

    Return the stats from the best (by macro F1) classifier in that set, along
    with the hyperparams used and the estimator itself.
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
            preprocessing = (
                'passthrough' if isinstance(classifier, ForwardSubsetClassifier)
                else preprocessor
            )
            pipe = Pipeline([
                ('preprocessor', preprocessing),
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
