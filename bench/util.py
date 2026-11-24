# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# util.py: miscellaneous code support
import joblib
from contextlib import contextmanager
from tqdm.auto import tqdm

from sklearn.model_selection import GridSearchCV, ParameterGrid


def fit_with_progress_bar(grid: GridSearchCV, X, y, *, label: str) -> None:
    total = grid.cv * len(ParameterGrid(grid.param_grid))

    with tqdm(total=total, desc=f"{label:<25}", unit="fit", leave=True) as bar:
        with cv_progress(bar):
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
