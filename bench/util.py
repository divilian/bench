# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# util.py: miscellaneous code support
import joblib
from contextlib import ExitStack, contextmanager
from tqdm.auto import tqdm

from sklearn.model_selection import GridSearchCV, ParameterGrid


def _progress_bar(param_grid, cv: int, label: str, **kwargs) -> tqdm:
    total = cv * len(ParameterGrid(param_grid))
    return tqdm(total=total, desc=f"{label:<25}", unit="fit", leave=True,
                **kwargs)


@contextmanager
def regression_progress_bars(param_grids, *, cv: int):
    with ExitStack() as stack:
        bars = {
            label: stack.enter_context(
                _progress_bar(param_grid, cv, label, position=position)
            )
            for position, (label, param_grid) in enumerate(param_grids)
        }
        yield bars


def fit_with_progress_bar(
    grid: GridSearchCV, X, y, *, label: str, bar: tqdm | None = None
) -> None:
    with ExitStack() as stack:
        if bar is None:
            bar = stack.enter_context(
                _progress_bar(grid.param_grid, grid.cv, label)
            )
        stack.enter_context(cv_progress(bar))
        grid.fit(X, y)


# Garbage to get parallel progress bars to work.
@contextmanager
def cv_progress(bar: tqdm):
    original_callback = joblib.parallel.BatchCompletionCallBack
    class ProgressCallback(original_callback):
        def __call__(self, *args, **kwargs):
            result = super().__call__(*args, **kwargs)
            bar.update(self.batch_size)
            return result

    joblib.parallel.BatchCompletionCallBack = ProgressCallback
    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = original_callback
