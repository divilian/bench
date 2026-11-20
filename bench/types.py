# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# types.py: defining common types
from typing import Literal

type Task = Literal["regression", "classification"]
type TaskChoice = Literal["auto", "regression", "classification"]
