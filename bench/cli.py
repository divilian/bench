# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# cli.py: argument parsing, interactive menus, orchestration
import argparse
from pathlib import Path
from typing import get_args

import polars as pl

from bench.data import separate_Xy, extract_vault, split_cat_num_cols
from bench.bench_types import Task, TaskChoice


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark for general-purpose ML algorithm comparison."
    )
    parser.add_argument(
        "filename",
        type=str,
        help="Path to data set (only CSV supported currently)."
    )
    parser.add_argument(
        "--dv",
        type=str,
        help="Name of dependent variable (must match data set header)."
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=get_args(TaskChoice.__value__),
        default="auto",
        help="Force classification or regression."
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=123,
        help="Seed."
    )
    return parser.parse_args(args)


def choose_dv(columns: list[str]) -> str:
    print("Choose a dependent variable:")
    for num, col in enumerate(columns, start=1):
        print(f"{num:3d}: {col}")
    while True:
        choice_str = input("> ")
        try:
            choice = int(choice_str)
            if 0 < choice < len(columns)+1:
                return columns[choice-1]
            else:
                print(f"(Please enter value between 1 and {len(columns)}.)")
                continue
        except (ValueError, TypeError):
            print("(Please enter a whole number.)")
            continue


def determine_task(task_arg: TaskChoice, column: pl.Series) -> Task:
    if task_arg == "auto":
        return "regression" if column.dtype.is_numeric() else "classification"
    else:
        return task_arg


def main():
    args = parse_args()
    if not Path(args.filename).is_file():
        raise FileNotFoundError(f"No such file {args.filename}.")
    if Path(args.filename).suffix.lower() != '.csv':
        raise ValueError(f"Only .csv files are (currently) supported.")
    df = pl.read_csv(args.filename)
    if args.dv is None:
        dv_name = choose_dv(df.columns)
    else:
        dv_name = args.dv

    if dv_name not in df.columns:
        raise ValueError(f"No such column {dv_name} in {args.filename}.")

    task = determine_task(args.task, df[dv_name])

    X, y = separate_Xy(df, dv_name)
    X_train_val, X_vault, y_train_val, y_vault = extract_vault(
        X,
        y,
        task,
        random_state=args.random_state,
    )
    cat_col_names, num_col_names = split_cat_num_cols(X_train_val)

    print(f"Performing {task} on {dv_name}...")

