# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# data.py: loading CSVs, validating columns, preparing i.v.'s and d.v.'s
import numpy as np
import polars as pl

def separate_Xy(
    df: pl.DataFrame,
    dv_col_name: str,
) -> tuple[pl.DataFrame, np.ndarray]:

    X = df.drop(dv_col_name)
    y = df[dv_col_name].to_numpy()
    return X, y

# Identifying numerical and categorical columns.
# Handling missing values.
# Encoding categorical variables.
# Scaling numerical features when appropriate.
# Creating a train/test split.
