# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# data.py: loading CSVs, validating columns, preparing i.v.'s and d.v.'s
import numpy as np
import polars as pl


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

# Handling missing values.
# Encoding categorical variables.
# Scaling numerical features when appropriate.
# Creating a train/test split.
