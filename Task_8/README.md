# News Classification — Separate AutoML Experiments

These scripts run independent AutoML experiments against the existing news-classification PostgreSQL pipeline.

## Important pipeline alignment

The scripts use the same data sources as Stage 07:

- PostgreSQL table: `article_features`
- PostgreSQL view: `articles_labeled`
- Target: `category`
- Existing split values: `train`, `test`, and `human`

They do **not** use the example CSV `prepared_dataset.csv`, nor example columns such as `headline` or `Category`.

The scripts preserve the Stage 06 split. The test and human-verified rows are not used to fit the feature preprocessors. Human-verified rows are used only for a separate evaluation when available.

## Why a shared helper is included

`automl_common.py` contains the PostgreSQL loader, feature preparation, and evaluation functions. Each library still has its own independent runner script. This avoids duplicating database and preprocessing logic and keeps the experiments comparable.

The helper:
1. Reads the Stage 06 `article_features` table.
2. Retrieves `title_clean` and `content_clean` from `articles_labeled`.
3. Uses the existing train/test/human assignments.
4. Imputes and scales numeric features using training rows only.
5. Builds title and article-text TF-IDF features using training rows only.
6. Reduces the text features to 100 SVD components to create a manageable dense feature table for AutoML libraries.

This is a separate compact representation for these AutoML comparisons; it does not overwrite Stage 06 features or the Stage 07 SVM model.

## Files

| File | Purpose |
|---|---|
| `automl_common.py` | Shared PostgreSQL loading and preprocessing |
| `lazypredict_news.py` | LazyPredict classifier screening |
| `flaml_news.py` | FLAML AutoML |
| `h2o_news.py` | H2O AutoML |
| `tpot_news.py` | TPOT pipeline search |
| `autogluon_news.py` | AutoGluon Tabular |
| `pycaret_news.py` | PyCaret model comparison |
| `requirements-*.txt` | Separate dependency lists |

## Database connection

The connection string is resolved in this order:

1. `DB_DSN` environment variable.
2. `dsn.txt` in the current directory.
3. `scraping/dsn.txt`.
4. `../scraping/dsn.txt`.

Do not commit `dsn.txt` or database credentials.

PowerShell example:

```powershell
$env:DB_DSN = "postgresql://USER:PASSWORD@HOST:5432/DATABASE"
```

## Run

First install the common dependencies and the dependency file for the experiment you want:

```powershell
pip install -r requirements-common.txt
pip install -r requirements-flaml.txt
python flaml_news.py
```

Replace the FLAML file and script with the matching pair for another experiment.

Examples:

```powershell
pip install -r requirements-h2o.txt
python h2o_news.py

pip install -r requirements-tpot.txt
python tpot_news.py

pip install -r requirements-autogluon.txt
python autogluon_news.py

pip install -r requirements-pycaret.txt
python pycaret_news.py

pip install -r requirements-lazypredict.txt
python lazypredict_news.py
```

Install and run one library at a time. AutoGluon, H2O, TPOT and some of their dependencies can be large or have Python-version constraints. Use a separate virtual environment if installation conflicts occur.

## Results

Each script writes its own folder under:

`outputs/08_automl_experiments/`

Expected common outputs include:
- `summary.json`
- `leaderboard.csv` (where supported)
- `classification_report_test.csv`
- `classification_report_human.csv` when human-verified rows exist
- `best_model_bundle.joblib` when the model object can be saved with joblib

Some libraries maintain their own model artefacts (notably AutoGluon). The AutoGluon model directory is saved under its experiment output folder.

## Interpretation cautions

- LazyPredict is a screening tool, not a hyperparameter-tuning or final-model-selection guarantee.
- FLAML, H2O, TPOT, AutoGluon and PyCaret use different search strategies and scoring behaviour. Compare them using the same held-out test and human-verified sets, but record their time budgets and feature representations.
- The compact SVD representation is not identical to Stage 07's full sparse TF-IDF representation. Results should therefore be described as separate AutoML experiments, not directly as an exact reproduction of Stage 07's SVM experiment.
- A high score against weak labels does not prove real-world accuracy. Give greater weight to the human-verified evaluation.
- These scripts have been generated from the known Stage 07 database contract. They have not been executed against your PostgreSQL database; check package compatibility and run each experiment separately.

