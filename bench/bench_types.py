# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# bench_types.py: defining common types (e.g., enums)
from typing import Literal

type Task = Literal["regression", "classification"]
type TaskChoice = Literal["auto", "regression", "classification"]
