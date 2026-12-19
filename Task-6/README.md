# Stage 06 — Feature Engineering & Model Experiments

## Overview

This stage converts labelled news articles into numerical and text-based features for machine learning.

It follows Stage 05 — EDA & Labelling.

**Input:** PostgreSQL view `articles_labeled`.

**Main outputs:**
- PostgreSQL table: `article_features`
- Saved model bundle: `model_bundle.joblib`
- Feature dictionary, experiment results, analysis charts and reports in `outputs/06_feature_engineering/`

The notebook also compares classification experiments and evaluates the effects of label leakage.

## 1. Database connection

The notebook connects to PostgreSQL using the `DB_DSN` environment variable or a `dsn.txt` file.

The DSN lookup order is:

1. `DB_DSN` environment variable
2. `dsn.txt`
3. `scraping/dsn.txt`
4. `../scraping/dsn.txt`

The notebook checks that `articles_labeled` exists before proceeding. Run Stage 05 in the same database first.

## 2. Modelling sample

The notebook selects a modelling sample from `articles_labeled`.

Default settings:

- `SAMPLE_N = 100000`
- `MAX_PER_DOMAIN = 5000`
- `MIN_CLASS_ROWS = 30`
- `RANDOM_SEED = 42`

The sample is capped per website to reduce publisher imbalance. Human-verified articles are included separately and held out from model training.

Categories with fewer than the configured minimum number of non-human-labelled training rows are excluded from the training categories.

## 3. Feature engineering

The notebook creates several feature groups.

### A. Title features

- Character and word counts
- Average word length
- Digit count
- Uppercase ratio
- Punctuation counts
- Unique-word ratio

### B. Article-body features

- Article length
- Sentence and paragraph counts
- Average sentence and word length
- Digit and uppercase ratios
- Log-transformed length features

### C. URL features

- URL length
- Path depth
- Slug length and word count
- HTTPS indicator
- Query-string indicator

The URL section is calculated but excluded from honest model experiments because it was also used by the Stage 05 labelling rules.

### D. Date and time features

- Publication hour and weekday
- Weekend indicator
- Cyclical hour and weekday encoding
- Article age at scraping
- Date availability indicator

Some CC-NEWS records may contain archive crawl dates rather than original publication dates. This limitation is considered when interpreting time-based features.

### E. Topic keyword features

The notebook counts topic-related keywords in headlines and article text.

These keywords overlap with the Stage 05 labelling lexicon. Therefore, they are treated as leakage-prone and used only in the deliberately leaky demonstration experiment.

### F. Text features

- Title TF-IDF
- Article-body TF-IDF
- Unigrams and bigrams
- N-gram analysis
- Optional title embeddings

Embeddings are disabled by default. They can be enabled with `USE_EMBEDDINGS = True`, which requires `sentence-transformers`.

## 4. Feature dictionary

The notebook creates `feature_dictionary.csv`.

It documents each feature group, including:

- Feature source and calculation
- Data type
- Missing-value handling
- Availability at prediction time
- Potential leakage risk
- Whether the feature is used in an honest experiment or a leakage demonstration

## 5. Leakage-safe model preparation

The notebook applies safeguards to reduce data leakage:

- Human-verified articles are not used for model training.
- The remaining data is split by headline group to reduce the risk of syndicated stories appearing in both training and testing sets.
- Imputers, scalers, encoders and TF-IDF vectorizers are fitted on training data only.
- Domain statistics are calculated from the training split only.
- URL-section and topic-keyword signals are excluded from honest experiments because Stage 05 used them to create weak labels.

## 6. Classification experiments

The notebook uses `LinearSVC` to compare four experiments:

| Experiment | Features |
|---|---|
| E1 — Metadata-only | Numeric metadata and domain features |
| E2 — Text-only | Title and article-body TF-IDF |
| E3 — Combined | Metadata and text features |
| E4 — Leaky demonstration | Text features plus URL section and topic keywords |

Results are measured against:

- The weak-label test split
- Human-verified articles, when available

The fourth experiment is deliberately leaky. Its results must not be presented as evidence of genuine model performance because it uses signals that contributed to the original labelling rules.

## 7. Feature analysis

The notebook performs:

- Numeric feature correlation analysis
- Mutual-information analysis
- Chi-square analysis for informative terms per category
- N-gram analysis
- Per-category classification reporting

It selects the best honest experiment using the available human-label macro-F1 score when human-verified test rows are available; otherwise, it uses the weak-label test macro-F1 score.

## 8. Saving engineered features and model

The notebook writes the numeric engineered features and associated metadata to the PostgreSQL table:

`article_features`

It also saves the fitted transformers and selected best honest model in:

`outputs/06_feature_engineering/model_bundle.joblib`

The saved bundle includes the class labels, imputer, scaler, domain encoder, TF-IDF vectorizers, domain statistics, numeric feature columns, selected experiment and model.

The PostgreSQL feature table contains the numeric engineered features and does not store the full sparse TF-IDF matrices.

## 9. Output files

All outputs are saved under:

`outputs/06_feature_engineering/`

| Output | Description |
|---|---|
| `feature_dictionary.csv` | Feature definitions and leakage assessment |
| `experiment_results.csv` | Results of the four experiments |
| `01_experiments.png` | Experiment accuracy comparison |
| `02_correlation.png` | Numeric feature correlation |
| `03_mutual_information.png` | Mutual-information analysis |
| `top_terms_per_category.csv` | Most informative terms per category |
| `classification_report_best.csv` | Classification report for the selected honest experiment |
| `model_bundle.joblib` | Fitted transformers and selected model |
| `feature_engineering_summary.json` | Sample details and experiment summary |
| `title_embeddings.npy` | Optional embeddings, only when enabled |

## 10. Configuration

Important settings include:

- `SAMPLE_N = 100000`
- `MAX_PER_DOMAIN = 5000`
- `TEXT_CHARS = 3000`
- `TITLE_TFIDF_FEATURES = 5000`
- `BODY_TFIDF_FEATURES = 15000`
- `MIN_CLASS_ROWS = 30`
- `USE_EMBEDDINGS = False`
- `EMBEDDING_ROWS = 5000`
- `RANDOM_SEED = 42`

Reduce `SAMPLE_N` for a quicker trial run. Enable embeddings only when the optional dependency and available compute resources are ready.

## 11. Run order

1. Complete Stage 03 — News Data Preprocessing.
2. Complete Stage 04 — Data Validation & Quality Assessment.
3. Complete Stage 05 — EDA & Labelling.
4. Complete the human-review process in Stage 05 when possible.
5. Confirm that `articles_labeled` exists in the same PostgreSQL database.
6. Run this notebook.
7. Review the experiment results, especially the human-verified metrics and the leakage demonstration.

**Output of this stage:** A model-ready feature dataset, feature analysis, classification experiment results and a saved model bundle.
