# Bench v1.0 -- general-purpose harness for comparing supervised ML algorithms
# cli.py: argument parsing, interactive menus, orchestration
import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import get_args

import polars as pl
import polars.selectors as cs
import numpy as np

from bench.data import (
    default_feature_omissions,
    separate_Xy,
    extract_vault,
    split_cat_num_cols,
    univariate_r2,
    univariate_macro_f1,
)
from bench.bench_types import Task, TaskChoice
from bench.classification import benchmark_classification, CLASSIFIER_FACTORIES
from bench.regression import (
    benchmark_regression,
    NUM_CV_FOLDS,
    REGRESSOR_FACTORIES,
)


# ANSI codes for highlighting text.
DIM = "\033[38;2;90;90;90m"
IV = "\033[93m"
CLASSIFICATION_ALG = "\033[38;2;255;165;0m"
ALG = "\033[94m"
DV = "\033[91m"
TASK = "\033[1m"
IMPORTANT = "\033[1m"
RESET = "\033[0m"


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark for general-purpose ML algorithm comparison."
    )
    parser.add_argument(
        "filename",
        type=str,
        help="Path to a CSV data set or a Bench JSON metadata file."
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
        default=None,
        help="Force classification or regression."
    )
    parser.add_argument(
        "--omit-cols",
        nargs="*",
        default=None,
        metavar="COLUMN",
        help="Names of columns to exclude from analysis."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="RNG seed."
    )
    parser.add_argument(
        "--only-algs",
        nargs="+",
        choices=sorted(REGRESSOR_FACTORIES.keys() | CLASSIFIER_FACTORIES.keys()),
        metavar="ALG",
        help="Algorithms to run. Choose from %(choices)s."
    )
    parser.add_argument(
        "--skip-algs",
        nargs="+",
        choices=sorted(REGRESSOR_FACTORIES.keys() | CLASSIFIER_FACTORIES.keys()),
        metavar="ALG",
        help="Algorithms to skip. Choose from %(choices)s."
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Use only the first value of each hyperparameter in each grid."
    )
    parser.add_argument(
        "-v", "--vault", action="store_true",
        help="Report final held-out scores for each model."
    )
    return parser.parse_args(args)


def describe_column(column: pl.Series) -> tuple[str, str]:
    values = column.drop_nulls()
    if column.dtype.is_numeric():
        if column.dtype.is_float():
            values = values.drop_nans()
        mean = values.mean()
        stdev = values.std()
        min_val = values.min()
        max_val = values.max()
        mean_text = "n/a" if mean is None else f"{mean:>6.1f}"
        stdev_text = "n/a" if stdev is None else f"{stdev:>6.1f}"
        min_text = "n/a" if min_val is None else f"{min_val:>7.1f}"
        max_text = "n/a" if max_val is None else f"{max_val:>7.1f}"
        return (
            f"# {column.name}",
            f"mean={mean_text}, stdev={stdev_text}, " +
                f"min={min_text}, max={max_text}"
        )

    proportions = (
        values.rename("value")
        .value_counts(name="prop", normalize=True)
        .sort(["prop", "value"], descending=[True, False])
        .head(3)
    )
    summary = ", ".join(
        f"{value!r} ({prop:.1%})" for value, prop in proportions.rows()
    )
    return f"• {column.name}", summary or "no values"


def choose_dv(df: pl.DataFrame, default: str | None = None) -> str:
    columns = sorted(df.columns)
    descriptions = [describe_column(df[col]) for col in columns]
    width = max((len(label) for label, _ in descriptions), default=0)
    print("\nChoose your dependent variable (or (q)uit):")
    for num, (label, summary) in enumerate(descriptions, start=1):
        color = DV if columns[num-1] == default else IV
        saved = "  [saved]" if columns[num-1] == default else ""
        print(f"{num:3d}: {color}{label:<{width}}{RESET}  {summary}{saved}")
    default_num = columns.index(default) + 1 if default is not None else None
    prompt = f"d.v. [{default_num}]> " if default_num is not None else "d.v.> "
    while True:
        choice_str = input(prompt).strip()
        if choice_str.lower().startswith('q'):
            sys.exit("No dependent variable selected.")
        try:
            choice = (
                default_num if not choice_str and default_num is not None
                else int(choice_str)
            )
            if 0 < choice < len(columns)+1:
                print(f"Using {DV}{columns[choice-1]}{RESET} as d.v.")
                return columns[choice-1]
            else:
                print(f"(Please enter value between 1 and {len(columns)}.)")
                continue
        except (ValueError, TypeError):
            print("(Please enter a whole number.)")
            continue


def r2_color(score: float) -> str:
    intensity = round(90 + (255 - 90) * min(abs(score), 1.0))
    if score < 0:
        return f"\033[38;2;{intensity};0;0m"
    return f"\033[38;2;0;{intensity};0m"


def specify_omissions(
    df: pl.DataFrame,
    dv_name: str,
    training_features: pl.DataFrame,
    training_target: pl.Series,
    initial_omissions: set[str] | None = None,
    *,
    task: Task = "regression",
) -> set[str]:
    columns = sorted(set(df.columns) - {dv_name})
    descriptions = [describe_column(training_features[col]) for col in columns]
    width = max((len(label) for label, _ in descriptions), default=0)
    metric, scorer = (
        ("R²", univariate_r2) if task == "regression"
        else ("Macro F1", univariate_macro_f1)
    )
    scores = [
        scorer(training_features[col], training_target)
        for col in columns
    ]
    score_labels = [
        f"{metric}={score:.4f}" if score is not None else f"{metric}=n/a"
        for score in scores
    ]
    score_width = max(9, max(map(len, score_labels), default=0))
    nums_to_omit = {
        num for num, col in enumerate(columns, start=1)
        if initial_omissions is not None and col in initial_omissions
    }
    while True:
        print("\nSpecify columns to *omit* (0 or (d)one, or (q)uit):")
        for num, ((label, summary), score, score_label) in enumerate(
            zip(descriptions, scores, score_labels), start=1
        ):
            score_field = f"{score_label:<{score_width}}"
            if num in nums_to_omit:
                print(
                    f"{num:3d}: {DIM}{label:<{width}}  {score_field}  {summary}"
                    f"  OMITTED{RESET}"
                )
            else:
                if score is not None:
                    score_field = f"{r2_color(score)}{score_field}{RESET}"
                print(
                    f"{num:3d}: {IV}{label:<{width}}{RESET}"
                    f"  {score_field}  {summary}"
                )
        choice_str = input("omit> ").strip().lower()
        try:
            if choice_str.strip().startswith("q"):
                sys.exit()
            range_match = re.fullmatch(r"([0-9]+)\s*[-,]\s*([0-9]+)", choice_str)
            if range_match:
                start, end = map(int, range_match.groups())
                if 1 <= start <= end <= len(columns):
                    nums_to_omit.update(range(start, end + 1))
                else:
                    print(f"(Enter an ascending range from 1 to {len(columns)}.)")
                continue
            choice = (
                0 if not choice_str or choice_str.startswith("d")
                else int(choice_str)
            )
            if choice == 0:
                if columns and len(nums_to_omit) == len(columns):
                    print("(Select at least one feature before continuing.)")
                    continue
                return {columns[cn-1] for cn in list(nums_to_omit)}
            elif 0 < choice < len(columns)+1:
                if choice not in nums_to_omit:
                    nums_to_omit |= {choice}
                else:
                    nums_to_omit -= {choice}
            else:
                print(f"(Please enter value between 0 and {len(columns)}.)")
                continue
        except (ValueError, TypeError):
            print("(Enter a number, a range like 5-93, d(one) or q(uit).)")
            continue


def choose_algorithms(
    factories,
    saved_algorithms: set[str] | None = None,
) -> set[str]:
    color = CLASSIFICATION_ALG if factories is CLASSIFIER_FACTORIES else ALG
    algorithms = list(factories)
    width = max(map(len, algorithms), default=0)
    enabled = set(algorithms)
    if saved_algorithms is not None:
        enabled.intersection_update(saved_algorithms)

    while True:
        print("\nChoose algorithms to omit (0 or (d)one, or (q)uit):")
        for num, algorithm in enumerate(algorithms, start=1):
            description, _ = factories[algorithm]
            label = f"{algorithm:<{width}}  {description}"
            if algorithm in enabled:
                print(f"{num:3d}: {color}{label}{RESET}")
            else:
                print(f"{num:3d}: {DIM}{label}  OMITTED{RESET}")

        choice_str = input("algs> ").strip().lower()
        try:
            if choice_str.strip().startswith("q"):
                sys.exit()
            range_match = re.fullmatch(
                r"([0-9]+)\s*[-,]\s*([0-9]+)", choice_str
            )
            if range_match:
                start, end = map(int, range_match.groups())
                if 1 <= start <= end <= len(algorithms):
                    enabled.difference_update(algorithms[start - 1:end])
                else:
                    print(
                        f"(Enter an ascending range from 1 to {len(algorithms)}.)"
                    )
                continue
            choice = (
                0 if not choice_str or choice_str.startswith("d")
                else int(choice_str)
            )
        except ValueError:
            print("(Enter a number, a range like 2-5, d(one) or q(uit).)")
            continue

        if choice == 0:
            if enabled:
                return enabled
            print("(Enable at least one algorithm to continue.)")
        elif 1 <= choice <= len(algorithms):
            algorithm = algorithms[choice - 1]
            if algorithm in enabled:
                enabled.remove(algorithm)
            else:
                enabled.add(algorithm)
        else:
            print(f"(Please enter a value between 0 and {len(algorithms)}.)")


def determine_task(task_arg: TaskChoice, column: pl.Series) -> Task:
    if task_arg == "auto":
        return "regression" if column.dtype.is_numeric() else "classification"
    else:
        return task_arg


def read_run_metadata(
    path: Path,
) -> tuple[Path, str, set[str], set[str] | None, Task | None]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Bench JSON file {path}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    input_file = metadata.get("input_file")
    dv_name = metadata.get("dependent_variable")
    omissions = metadata.get("omitted_columns")
    if not isinstance(input_file, str) or not input_file:
        raise ValueError(f"Expected a CSV path in 'input_file' in {path}.")
    if not isinstance(dv_name, str):
        raise ValueError(
            f"Expected a column name in 'dependent_variable' in {path}."
        )
    if not isinstance(omissions, list) or not all(
        isinstance(col, str) for col in omissions
    ):
        raise ValueError(
            f"Expected column names in 'omitted_columns' in {path}."
        )

    algorithms = metadata.get("algorithm_ids")
    if algorithms is not None and (
        not isinstance(algorithms, list)
        or not all(isinstance(algorithm, str) for algorithm in algorithms)
    ):
        raise ValueError(f"Expected names in 'algorithm_ids' in {path}.")

    csv_path = Path(input_file)
    if not csv_path.is_absolute():
        # Older runs saved the CSV path as typed on the command line.
        beside_json = path.parent / csv_path
        if beside_json.is_file() or not csv_path.is_file():
            csv_path = beside_json
    saved_algorithms = None if algorithms is None else set(algorithms)
    if saved_algorithms is not None and "tree-clf" in saved_algorithms:
        saved_algorithms.remove("tree-clf")
        saved_algorithms.add("pruned-tree")
    return csv_path, dv_name, set(omissions), saved_algorithms, metadata.get("task")


def main():

    # Show tables as wide as possible, and other display tweaks.
    pl.Config.set_tbl_width_chars(shutil.get_terminal_size().columns)
    pl.Config.set_fmt_str_lengths(100)
    pl.Config.set_float_precision(4)
    pl.Config.set_tbl_rows(-1)

    args = parse_args()
    only_tasks = set()
    if args.only_algs:
        selected = set(args.only_algs)
        if selected <= REGRESSOR_FACTORIES.keys():
            only_tasks.add("regression")
        if selected <= CLASSIFIER_FACTORIES.keys():
            only_tasks.add("classification")
        if not only_tasks:
            sys.exit("--only-algs cannot mix classification-only and "
                     "regression-only algorithms.")
        if args.task in ("regression", "classification"):
            if args.task not in only_tasks:
                sys.exit(f"The selected algorithms cannot all run "
                         f"with --task {args.task}.")
            only_tasks = {args.task}
    elif args.task in ("regression", "classification"):
        only_tasks = {args.task}

    csv_path = Path(args.filename)
    if not csv_path.is_file():
        raise FileNotFoundError(f"No such file {args.filename}.")
    saved_task = None
    saved_dv = None
    saved_omissions = None
    saved_algorithms = None
    if csv_path.suffix.lower() == ".json":
        csv_path, saved_dv, saved_omissions, saved_algorithms, saved_task = (
            read_run_metadata(csv_path)
        )
    if csv_path.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV data file or Bench JSON metadata.")
    if not csv_path.is_file():
        raise FileNotFoundError(f"No such data file {csv_path}.")

    df = pl.read_csv(csv_path)

    menu_df = df
    if args.dv is None and len(only_tasks) == 1:
        columns = [
            col for col in df.columns
            if determine_task("auto", df[col]) in only_tasks
        ]
        if not columns:
            sys.exit(f"No eligible dependent variables for {next(iter(only_tasks))}.")
        menu_df = df.select(columns)

    while True:
        if args.dv is None:
            if saved_dv is not None and saved_dv not in df.columns:
                raise ValueError(f"No such saved column {saved_dv!r} in {csv_path}.")
            default = saved_dv if saved_dv in menu_df.columns else None
            dv_name = choose_dv(menu_df, default)
        else:
            dv_name = args.dv

        if dv_name not in df.columns:
            raise ValueError(f"No such column {dv_name} in {csv_path}.")

        if args.task in ("regression", "classification"):
            column_task = determine_task("auto", df[dv_name])
            if column_task != args.task:
                required = "numeric" if args.task == "regression" else "categorical"
                sys.exit(f"{args.task.capitalize()} requires a {required} "
                         f"dependent variable. Check --dv {dv_name!r}.")

        task_arg = args.task
        if (task_arg is None and not args.only_algs and dv_name == saved_dv
                and saved_task in get_args(Task.__value__)):
            task_arg = saved_task
        task = determine_task(task_arg or "auto", df[dv_name])

        if only_tasks and task not in only_tasks:
            sys.exit(f"The selected algorithms cannot all run {task} "
                     f"on {dv_name!r}.")

        present = df[dv_name].is_not_null()
        if df[dv_name].dtype.is_float():
            present = present & df[dv_name].is_not_nan()
        labeled = df.filter(present)
        dropped = df.height - labeled.height
        if dropped:
            print(f"Dropped {dropped:,} rows with missing {dv_name!r}; "
                  f"using {labeled.height:,} labeled rows.")

        X, y = separate_Xy(labeled, dv_name)
        X = X.with_columns(cs.boolean().cast(pl.String))
        try:
            if not labeled.height:
                raise ValueError("No labeled rows remain.")
            if task == "classification":
                labels, counts = np.unique(y, return_counts=True)
                if len(labels) < 2:
                    raise ValueError("Classification requires at least two classes.")
                if counts.min() == 1:
                    raise ValueError(
                        f"Class {labels[counts.argmin()]!r} occurs only once. "
                        "A stratified vault split needs at least two rows per class."
                    )
            X_train_val, X_vault, y_train_val, y_vault = extract_vault(
                X,
                y,
                task,
                random_state=args.seed,
            )
            if task == "classification":
                labels, counts = np.unique(y_train_val, return_counts=True)
                if counts.min() < NUM_CV_FOLDS:
                    raise ValueError(
                        f"Class {labels[counts.argmin()]!r} has {counts.min()} "
                        f"training rows after the vault split; {NUM_CV_FOLDS}-fold "
                        f"classification needs at least {NUM_CV_FOLDS} per class."
                    )
            elif X_train_val.height < 2 * NUM_CV_FOLDS:
                raise ValueError(
                    f"Only {X_train_val.height} training rows remain after the "
                    f"vault split; regression needs at least {2 * NUM_CV_FOLDS}."
                )
        except ValueError as exc:
            message = f"Cannot use {dv_name!r} as the dependent variable: {exc}"
            if args.dv is not None:
                sys.exit(message)
            print(message, "Choose another dependent variable.")
            continue
        df = labeled
        break
    cols_to_omit = args.omit_cols
    if cols_to_omit is None:
        initial_omissions = saved_omissions
        if initial_omissions is None:
            initial_omissions = default_feature_omissions(X_train_val)
        training_target = pl.Series(y_train_val)
        cols_to_omit = list(specify_omissions(
            df, dv_name, X_train_val, training_target, initial_omissions, task=task
        ))
    if dv_name in cols_to_omit:
        raise ValueError(f"Cannot omit dependent variable '{dv_name}'.")
    X = X.drop(cols_to_omit)
    X_train_val = X_train_val.drop(cols_to_omit)

    cat_col_names, num_col_names = split_cat_num_cols(X_train_val)

    print(
        f"\nPerforming {TASK}{task}{RESET} on {DV}{dv_name}{RESET}",
        f" {IMPORTANT}in QUICK mode{RESET}" if args.quick else "",
        f", using {len(cat_col_names)+len(num_col_names)} features:",
        sep="",
    )
    if cat_col_names:
        print(f"  {DIM}(cat){RESET} {IV}" +
            f"{RESET}, {IV}".join(cat_col_names) + f"{RESET}")
    if num_col_names:
        print(f"  {DIM}(num){RESET} {IV}" +
            f"{RESET}, {IV}".join(num_col_names) + f"{RESET}")

    if task == "regression":
        factories = REGRESSOR_FACTORIES
        benchmark = benchmark_regression
    else:
        factories = CLASSIFIER_FACTORIES
        benchmark = benchmark_classification

    if args.only_algs is None and args.skip_algs is None:
        algorithm_ids = choose_algorithms(factories, saved_algorithms)
    elif args.only_algs is None and args.skip_algs is not None:
        algorithm_ids = set(factories) - set(args.skip_algs)
        if not algorithm_ids:
            sys.exit(f"No {task} algorithms remain after --skip-algs.")
    elif args.only_algs is not None and args.skip_algs is None:
        incompatible = [a for a in args.only_algs if a not in factories]
        if incompatible:
            other = "regression" if task == "classification" else "classification"
            sys.exit(
                f"--only-algs: {', '.join(incompatible)} only available for "
                f"{other}. Available {task} algorithms: {', '.join(factories)}."
            )
        algorithm_ids = set(args.only_algs)
    else:
        sys.exit(
            f"Only one of {'only-algs', 'skip-algs'} can be specified."
        )

    if not algorithm_ids:
        sys.exit("Select at least one algorithm.")

    results = benchmark(
        X_train_val,
        y_train_val,
        cat_col_names,
        num_col_names,
        seed=args.seed,
        algorithm_ids=algorithm_ids,
        quick=args.quick,
        vault=(X_vault.drop(cols_to_omit), y_vault) if args.vault else None,
    )

    table = pl.DataFrame([
        {
            "Model": result.model_name,
            "Hyperparameters": ", ".join(
                f"{name}={value:.4g}"
                if isinstance(value, (float, np.floating))
                else f"{name}={value}"
                for name, value in result.hyperparams.items()
            ) or "—",
            **({
                "CV MSE": float(result.mean_mse),
                "CV R²": float(result.mean_r2),
                **({
                    "Vault MSE": result.vault_mse,
                    "Vault R²": result.vault_r2,
                } if args.vault else {}),
            } if task == "regression" else {
                "CV Macro F1": float(result.mean_f1_macro),
                "CV Accuracy": float(result.mean_accuracy),
                **({
                    "Vault Macro F1": result.vault_f1_macro,
                    "Vault Accuracy": result.vault_accuracy,
                } if args.vault else {}),
            }),
        }
        for result in results
    ]).sort(
        "CV MSE" if task == "regression" else "CV Macro F1",
        descending=task == "classification",
    )
    if args.vault:
        print("If these scores influence model choice or tuning, "
              "use a fresh holdout for your final evaluation.")
    print(table)
    results_path = Path(f"{csv_path.stem}_out.csv")
    metadata_path = Path(f"{csv_path.stem}_out.json")
    existing_outputs = [
        str(path) for path in (results_path, metadata_path)
        if path.exists()
    ]
    if (
        not existing_outputs
        or input(
            f"Overwrite {', '.join(existing_outputs)}? (y/n) "
        ).lower().startswith("y")
    ):
        metadata = {
            "input_file": str(csv_path.resolve()),
            "task": task,
            "dependent_variable": dv_name,
            "feature_columns": X.columns,
            "omitted_columns": sorted(set(cols_to_omit)),
            "algorithm_ids": sorted(algorithm_ids),
            "seed": args.seed,
            "quick": args.quick,
            "cv_folds": NUM_CV_FOLDS,
        }
        table.write_csv(results_path)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote results to {results_path} and metadata to",
            f"{metadata_path}.")

