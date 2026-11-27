# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# regression.py -- regression models and hyperparam grids
from dataclasses import dataclass
from numbers import Integral, Number
from tqdm.auto import tqdm
from typing import Any, Protocol

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    RandomForestRegressor,
    BaggingRegressor,
    AdaBoostRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, ParameterGrid, cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

from bench.data import make_preprocessor
from bench.util import fit_with_progress_bar, regression_progress_bars


NUM_CV_FOLDS = 10

@dataclass(frozen=True)
class RegressionResult:
    model_name: str
    hyperparams: dict
    mean_mse: float
    mean_r2: float
    vault_mse: float | None = None
    vault_r2: float | None = None


# A reg spec is a 2-tuple with a (possibly decorated) regressor model object, 
# and a dict of hyperparameters.
RegressorSpec = tuple[BaseEstimator, dict[str, Any]]

# A reg factory is a function that returns a reg spec.
class RegressorFactory(Protocol):
    def __call__(
        self,
        cat_cols: list[str],
        num_cols: list[str],
        *,
        seed: int,
        min_train_rows: int,
    ) -> RegressorSpec: ...


def make_regressors(
    cat_cols: list[str],
    num_cols: list[str],
    *,
    seed: int,
    min_train_rows: int,
    algorithm_ids: set[str] | None = None,
) -> dict[str, tuple[BaseEstimator, dict[str, Any]]]:
    """
    Generate the regression algorithms and their hyperparameter settings.
    """
    return {
        algorithm_id: factory(
            cat_cols,
            num_cols,
            seed=seed,
            min_train_rows=min_train_rows,
        )
        for algorithm_id, (_, factory) in REGRESSOR_FACTORIES.items()
        if algorithm_ids is None or algorithm_id in algorithm_ids
    }


def make_linear_reg(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    return (LinearRegression(), {})


def make_forward_subset_linear_reg(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> RegressorSpec:

    n_predictors = len(cat_cols) + len(num_cols)
    return (
        ForwardSubset(LinearRegression(), cat_cols, num_cols),
        {
            'model__subset_size': range(1, n_predictors+1, 5),
        },
    )


def make_forward_subset_ridge(
    cat_cols,
    num_cols,
    *,
    seed,
    min_train_rows: int,
    **kwargs,
) -> RegressorSpec:

    n_predictors = len(cat_cols) + len(num_cols)
    return (
        ForwardSubset(Ridge(max_iter=int(1e5)), cat_cols, num_cols),
        {
            'model__subset_size': range(1, n_predictors + 1),
            'model__estimator__alpha': (
                min_train_rows * np.logspace(-6, 2, 5)
            )
        },
    )


def make_lasso(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    return (
        Lasso(
            max_iter=int(1e6),
            tol=1e-5,
            selection='random',
            random_state=seed,
        ),
        {
            'model__alpha': np.logspace(-5, 0, 10),
        }
    )



def make_tree_with_pruning(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> RegressorSpec:

    return (
        DTWithPathPruning(
            min_samples_leaf=5,
            seed=seed,
            max_depth=None,
        ),
        {
            #'model__max_depth': None,   # let path_fraction dictate depth
            'model__path_fraction': np.linspace(0.0, 1.0, 20),
        },
    )


def make_bagged_trees(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    return (
        BaggingRegressor(
            bootstrap=True,
            oob_score=False,  # We'll just use CV for consistency with others
            estimator=DecisionTreeRegressor(
                min_samples_leaf=5,
            )
        ),
        {
            'model__n_estimators': range(40, 120, 20),
            'model__estimator__max_depth': range(1, 10),
        }
    )


def make_random_forest(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    n_predictors = len(cat_cols) + len(num_cols)
    return (
        RandomForestRegressor(
            n_estimators=100,
            criterion='squared_error',
        ),
        {
            'model__max_depth':[5,10,20,40,None],
            'model__max_features':list(range(5,n_predictors//2)) + ['sqrt'],
        },
    )


def make_pcr_ridge(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    n_predictors = len(cat_cols) + len(num_cols)
    return (
        Pipeline([
            ('pca', PCA()),
            ('ridge', Ridge()),
        ]),
        {
            'model__pca__n_components': range(1, n_predictors),
            'model__ridge__alpha': np.logspace(-4, 4, 20)
        },
    )


def make_svm(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    n_predictors = len(cat_cols) + len(num_cols)
    return (
        SVR(),
        {
            'model__kernel': ['linear','rbf','poly'],
            'model__C': np.logspace(-4, 2, 10)
        },
    )


def make_adaboosted_trees(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> RegressorSpec:

    return (
        AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                criterion="squared_error",
            ),
            n_estimators=50,
        ),
        {
            'model__learning_rate': np.logspace(-2,2,10),
            'model__estimator__max_depth': range(1,5),
        },
    )


def make_gradboosted_trees(
    cat_cols,
    num_cols,
    *,
    seed,
    **kwargs,
) -> RegressorSpec:

    return (
        GradientBoostingRegressor(
            n_estimators=50,
        ),
        {
            'model__learning_rate': np.logspace(-2,2,10),
            'model__max_depth': range(1,5),
        },
    )


def make_xgboost(cat_cols, num_cols, *, seed, **kwargs) -> RegressorSpec:
    return (
        XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        ),
        {
            'model__n_estimators': [200, 500],
            'model__max_depth': [3, 6],
            'model__learning_rate': [0.1, 0.05],
        },
    )


def make_knn(
    cat_cols,
    num_cols,
    *,
    seed,
    min_train_rows: int,
    **kwargs,
) -> RegressorSpec:
    return (
        KNeighborsRegressor(),
        {
            'model__n_neighbors': range(1, min(100, min_train_rows) + 1),
        },
    )


# *The master list of algorithms Bench will perform. (These can be
# enabled/disabled via command-line args.) 
REGRESSOR_FACTORIES: dict[str, tuple[str, RegressorFactory]] = {
    # Each entry pairs a menu description with its model factory.
    'lin-reg': ('Linear Regression (OLS)', make_linear_reg),
    'subset-lin-reg': (
        'Linear Regression with forward subset selection',
        make_forward_subset_linear_reg,
    ),
    'subset-ridge': (
        'Ridge Regression with forward subset selection',
        make_forward_subset_ridge,
    ),
    'lasso': ('Lasso regression', make_lasso),
    'pruned-tree': (
        'Single decision tree with cost-complexity pruning',
        make_tree_with_pruning,
    ),
    'bagged-trees': ('Bagged decision trees', make_bagged_trees),
    'adaboosted-trees': ('AdaBoosted decision trees', make_adaboosted_trees),
    'gradboosted-trees': (
        'Gradient-boosted decision trees',
        make_gradboosted_trees,
    ),
    'xgboost': ('XGBoost regression', make_xgboost),
    'PCR-ridge': (
        'Principal components regression (with ridge reg)',
        make_pcr_ridge,
    ),
    'RF': ('Random Forest', make_random_forest),
    'SVM': ('Support Vector Regression', make_svm),
    'kNN': ('k-nearest-neighbors', make_knn),
}


class DTWithPathPruning(RegressorMixin, BaseEstimator):
    """Choose a pruning alpha from the training data's pruning path."""

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        # path_fraction selects a relative position in the sorted, distinct
        # pruning alphas computed from the current fit's training data. 0.0
        # selects the smallest alpha, 1.0 selects the largest, and intermediate
        # values select an index rounded down.
        path_fraction: float = 0.0,
        seed: int | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.path_fraction = path_fraction
        self.seed = seed

    def fit(self, X, y):
        if not 0.0 <= self.path_fraction <= 1.0:
            raise ValueError("path_fraction must be between 0 and 1.")

        tree = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed,
        )
        # Find the critical values of alpha (the tipping points where we would
        # be indifferent to pruning or not pruning one node) for this fold.
        alphas = np.unique(tree.cost_complexity_pruning_path(X, y).ccp_alphas)

        # Round to the nearest critical value approximately path_fraction
        # between "no pruning" and "all pruning."
        index = int(self.path_fraction * (len(alphas) - 1))
        self.ccp_alpha_ = float(alphas[index])

        # Okay, now that that's out of the way...actually fit the tree to this
        # fold's data with this ccp_alpha value.
        self.tree_ = tree.set_params(ccp_alpha=self.ccp_alpha_).fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict(X)


class ForwardSubset(RegressorMixin, BaseEstimator):
    """Select original predictors by forward CV, then refit OLS."""

    def __init__(
        self,
        # The underlying model that we're wrapping with this ForwardSubset.
        estimator: BaseEstimator,
        cat_cols: list[str],
        num_cols: list[str],
        *,
        # subset_size is the (exact) number of features that will be used by
        # this object, which will use forward greedy selection to find the
        # "best" subset of this size.
        subset_size: int | None = None,
    ):
        self.estimator = estimator
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.subset_size = subset_size

    def _make_pipeline(self, columns: list[str]) -> Pipeline:
        preprocessor = make_preprocessor(
            [col for col in columns if col in self.cat_cols],
            [col for col in columns if col in self.num_cols],
        )
        # A candidate column can be entirely missing in an inner training fold.
        preprocessor.set_params(
            categorical__cat_imputer__keep_empty_features=True,
            numeric__num_imputer__keep_empty_features=True,
        )
        return Pipeline([
            ('preprocessor', preprocessor),
            ('model', clone(self.estimator)),
        ])

    def fit(self, X: pl.DataFrame, y: np.ndarray):
        if (
            not isinstance(self.subset_size, Integral)
            or not 1 <= self.subset_size <= X.width
        ):
            raise ValueError("subset_size must be between 1 and X.width.")
        if self.subset_size is None:
            raise ValueError("Attempt to fit a non-init'd ForwardSubset.")

        selected = []
        remaining = list(X.columns)
        for _ in range(self.subset_size):
            scores = {}
            for column in remaining:
                candidate = self._make_pipeline([*selected, column])
                scores[column] = cross_val_score(
                    candidate,
                    X,
                    y,
                    scoring='neg_mean_squared_error',
                    cv=5,
                    error_score='raise',
                ).mean()
            best_column = max(scores, key=scores.__getitem__)
            selected.append(best_column)
            remaining.remove(best_column)

        self.pipeline_ = self._make_pipeline(selected).fit(X, y)
        self.selected_columns_ = selected
        return self

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        check_is_fitted(self, 'pipeline_')
        return self.pipeline_.predict(X)

    @property
    def display_name(self) -> str:
        return f"FwdSub({type(self.estimator).__name__})"


def regress(
    model: BaseEstimator,
    X: np.ndarray,
    y: pl.Series,
    hyperparams: dict[str, Any],
    label: str,
    *,
    bar: tqdm | None = None,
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
    fit_with_progress_bar(grid, X, y, label=label, bar=bar)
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
    algorithm_ids: set[str] | None = None,
    quick: bool = False,
    vault: tuple[pl.DataFrame, np.ndarray] | None = None,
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

    n_rows = X_train_val.height
    largest_val_fold = (n_rows + NUM_CV_FOLDS - 1) // NUM_CV_FOLDS
    min_train_rows = n_rows - largest_val_fold
    regressors = make_regressors(
        cat_cols,
        num_cols,
        seed=seed,
        min_train_rows=min_train_rows,
        algorithm_ids=algorithm_ids,
    )
    if quick:
        regressors = {
            algorithm_id: (
                regressor,
                {name: values[:1] for name, values in hyperparams.items()},
            )
            for algorithm_id, (regressor, hyperparams) in regressors.items()
        }
    result_objs = []
    param_grids = (
        (algorithm_id, hyperparams)
        for algorithm_id, (_, hyperparams) in regressors.items()
    )
    with regression_progress_bars(param_grids, cv=NUM_CV_FOLDS) as bars:
        for algorithm_id, (regressor, hyperparams) in regressors.items():
            preprocessing = (
                'passthrough' if isinstance(regressor, ForwardSubset)
                else preprocessor
            )
            pipe = Pipeline([
                ('preprocessor', preprocessing),
                ('model', regressor),
            ])
            results = regress(
                pipe,
                X_train_val,
                y_train_val,
                hyperparams,
                label=algorithm_id,
                bar=bars[algorithm_id],
            )
            vault_mse = None
            vault_r2 = None
            if vault is not None:
                X_vault, y_vault = vault
                predictions = results[2].predict(X_vault)
                vault_mse = float(mean_squared_error(y_vault, predictions))
                vault_r2 = float(r2_score(y_vault, predictions))
            metrics = results[0]
            hypers = {
                k.removeprefix('model__').removeprefix('estimator__'): (
                    float(np.round(v, 4)) if isinstance(v, Number) else v
                )
                for k, v in results[1].items()
            }
            result_objs.append(
                RegressionResult(
                    model_name=algorithm_id,
                    hyperparams=hypers,
                    mean_mse=-metrics['mean_test_neg_mean_squared_error'],
                    mean_r2=metrics['mean_test_r2'],
                    vault_mse=vault_mse,
                    vault_r2=vault_r2,
                )
            )
    return result_objs
