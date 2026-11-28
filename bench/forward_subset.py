from numbers import Integral

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from bench.data import make_preprocessor


class ForwardSubsetBase(BaseEstimator):
    """Select original predictors by forward CV, then refit the estimator."""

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
                    scoring=self.selection_scoring,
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
