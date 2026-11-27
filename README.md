![](./logo.png)

`bench` is a command-line tool for comparing the performance of sklearn models
on tabular CSV data. You give it a `.csv` file as input, choose a numeric
target, pick your features and algorithms, and compare cross-validated mean
squared error (MSE) and R² all in one table. This release supports regression.

## Install

With Python 3.12 or newer, run these commands from a checkout of this repository:

```bash
$ python3 -m venv .venv
$ source .venv/bin/activate
$ python -m pip install -e .
$ bench --help
```

## Quick start

Use a CSV with a header row, a numeric target, and at least one feature.
Included with `bench` is a sample CSV file, `wnba.csv`, which contains
statistics from past [Women's National Basketball
Association](https://www.wnba.com/) seasons.

(`bench` requires at least 20 rows after reserving its 20% holdout, so make
sure your CSV file has at least 25 rows.)

To launch `bench` and specify variables and algorithms interactively, simply
type:

```bash
$ bench my-data.csv
```

You can choose the dependent variable (a.k.a. response, a.k.a. target) by its
menu number. In the feature and algorithm menus, type a number to toggle that
entry, then press Enter to accept the selections. For a new CSV run, the
feature menu will start with these columns _deselected_:

- Names with a standalone `id`, such as `player_id` or `team-ID`.
- Categorical columns whose nonmissing values are all distinct, with at least
  two such values.
- Categorical columns with more than 100 distinct nonmissing values.

You can re-enable any of them in the menu. You can also supply choices at the
command line. This example performs regression on `pts` (a WNBA player's points
for the season), omitting three columns that would render this task trivial
(`fgm`, `fg3m`, `ftm`), and runs only the least-squares regression and Support
Vector Machine algorithms:

```bash
$ bench wnba.csv --dv pts --omit-cols fgm fg3m ftm --only-algs lin-reg SVM
```

### Try it with synthetic data

Run this in a directory where you want to create the example CSV and `bench`
output files.

```bash
$ python - <<'PY'
import csv
from random import Random

rng = Random(42)
with open("demo.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["size", "rooms", "neighborhood", "price"])
    for _ in range(80):
        size = rng.randint(700, 2400)
        rooms = rng.randint(2, 6)
        neighborhood = rng.choice(["North", "South", "West"])
        premium = {"North": 25_000, "South": 0, "West": 12_000}[neighborhood]
        price = round(40_000 + 140 * size + 7_000 * rooms + premium + rng.gauss(0, 8000))
        writer.writerow([size, rooms, neighborhood, price])
PY

$ bench demo.csv --dv price --only-algs lin-reg lasso --quick --omit-cols
```

An empty `--omit-cols` list keeps all features and skips the feature menu.

## Algorithms

Algorithm IDs are case-sensitive.

| Algorithm | ID |
| --- | --- |
| Ordinary least squares | `lin-reg` |
| Forward subset selection with OLS or ridge | `subset-lin-reg`, `subset-ridge` |
| Lasso | `lasso` |
| Principal components regression with ridge | `PCR-ridge` |
| Pruned decision tree | `pruned-tree` |
| Bagged trees and random forest | `bagged-trees`, `RF` |
| AdaBoost, gradient boosting, and XGBoost | `adaboosted-trees`, `gradboosted-trees`, `xgboost` |
| Support vector regression | `SVM` |
| k-nearest neighbors | `kNN` |

Use `--only-algs` to run a list of algorithms or `--skip-algs` to exclude a
list. `--seed N` sets the random seed used for the holdout split and supported
estimators. The default is 123.

### Hyperparameters

Every algorithm (except for `lin-reg`) has one or more hyperparameters which
are evaluated in a grid search. These are currently not exposed to the command
line, but check out `regression.py` and/or `classification.py` to change them
manually.

## Results and saved selections

`bench` uses 10-fold cross-validation on the remaining 80% of rows. For each
algorithm it chooses the settings with the lowest mean validation MSE, then
reports mean validation MSE and R² for those settings. The table is sorted by
MSE. These scores come from the folds used to choose the settings.
Pass `-v` or `--vault` to append **Vault MSE** and **Vault R²** to the
table and CSV. Each score uses the selected pipeline refitted on the full
training partition. If
these scores influence model choice or tuning, use a fresh holdout for your
final evaluation.

Numeric features are median-imputed and scaled. Categorical features are
imputed with their most frequent value and one-hot encoded. The feature menu's
univariate R² values are in-sample summaries of individual predictors on the
training and validation rows. The results table reports cross-validation
scores for entire models.

`bench` writes two files to the current directory and prompts before replacing
existing outputs:

- `bench_out.csv` contains the model comparison.
- `bench_out.json` records the input path, selections, and run settings.

To start from the saved target, feature, and algorithm selections:

```bash
$ bench bench_out.json
```

Pass `--quick` and any nondefault `--seed` again if you want to reuse those
settings. If you move the source CSV, update its path in the JSON file.

## License

[MIT](LICENSE)
