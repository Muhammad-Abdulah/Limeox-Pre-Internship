# Stage 05 — Exploratory Data Analysis & News Labelling

## Overview

This stage performs Exploratory Data Analysis (EDA) on the validated news articles and assigns topic labels for the downstream machine-learning workflow.

It follows Stage 04 — Data Validation & Quality Assessment.

**Input:** PostgreSQL view `articles_clean` and the related validation tables.

**Main outputs:**
- PostgreSQL table: `article_labels`
- PostgreSQL table: `label_review`
- PostgreSQL view: `articles_labeled`
- EDA reports, charts and human-review files in `outputs/05_eda_labeling/`

## 1. Database connection

The notebook connects to PostgreSQL using the `DB_DSN` environment variable or a `dsn.txt` file.

The DSN lookup order is:

1. `DB_DSN` environment variable
2. `dsn.txt`
3. `scraping/dsn.txt`
4. `../scraping/dsn.txt`

The notebook checks that `articles_clean` exists before proceeding. Run Stage 03 and Stage 04 in the same database first.

## 2. Exploratory Data Analysis

EDA is performed on the validated `articles_clean` view.

The analysis includes:

- Raw-to-clean article funnel and dataset completeness
- Missing values and field availability
- Duplicate URLs, repeated content and syndicated headlines
- Article and headline length distributions
- Website/domain distribution and concentration
- Publication-time patterns and scrape delays
- Relationships between title and article length
- Suspicious extraction patterns
- Frequent words in news headlines

PostgreSQL performs the large-scale aggregations. Pandas works with a sample selected using `SAMPLE_MOD = 20`, rather than loading the entire dataset into memory.

Suspicious patterns are reported for inspection; the notebook does not automatically delete articles based on these EDA findings.

## 3. Weak labelling

The notebook assigns news topics using two rule-based methods.

**Rule 1 — URL section matching**

The first matching URL path segment is used to assign a category.

**Rule 2 — Keyword matching**

If no URL section matches, the notebook checks the headline and the first 600 characters of article content.

The headline receives a higher weight than the article snippet. A label is assigned only when the minimum score and score-margin conditions are satisfied.

The eight categories are:

- Politics
- Business
- Sports
- Technology
- Entertainment
- Health & Science
- World
- Crime & Law

Articles that do not meet the labelling conditions remain `Unlabeled`. They are not automatically forced into a category.

The rules and labelling functions are tested before processing the articles.

## 4. Human review and label evaluation

The notebook creates a stratified human-review sample using category and labelling source groups.

The generated file is:

`outputs/05_eda_labeling/label_review_sample.csv`

Review the article headline and snippet, then fill in the `human_label` column using one of the allowed categories or `Other`.

Save the completed file as CSV UTF-8 under the same filename.

The notebook evaluates weak labels against the human-reviewed labels using:

- Sample accuracy
- Population-weighted accuracy
- Cohen's kappa
- Per-category precision and recall
- Confusion matrix

At least 50 completed review rows are required before the evaluation section reports its metrics.

## 5. Final labelled dataset

The notebook creates the PostgreSQL view:

`articles_labeled`

It combines the clean articles with weak labels and human-review labels.

The `final_category` field follows this priority:

1. Human label, when available
2. Weak label, when available
3. `Unlabeled`, otherwise

The `human_verified` field identifies articles with human-reviewed labels.

This view is the input for Stage 06 — Feature Engineering.

## 6. Output files

The notebook saves its outputs under:

`outputs/05_eda_labeling/`

| Output | Description |
|---|---|
| `01_funnel.png` | Raw-to-clean data funnel |
| `02_text_lengths.png` | Headline and article length analysis |
| `03_sources.png` | Website distribution |
| `04_months.png` | Monthly publication patterns |
| `05_weekday_hour.png` | Publication weekday and hour patterns |
| `06_length_by_domain.png` | Article length by website |
| `07_top_words.png` | Frequent headline words |
| `08_label_coverage.png` | Category and labelling-source coverage |
| `09_confusion_matrix.png` | Human versus weak-label comparison |
| `source_distribution.csv` | Website distribution statistics |
| `suspicious_patterns.csv` | Suspicious extraction-pattern summary |
| `label_review_sample.csv` | Sample for manual human review |
| `label_quality_by_category.csv` | Per-category label evaluation |
| `eda_labeling_summary.json` | EDA and labelling summary |
| `findings.json` | Recorded findings and interpretations |

## 7. Configuration

The main settings are:

- `SAMPLE_MOD = 20`
- `LABEL_CHUNK = 20000`
- `LABEL_ROW_LIMIT = None`
- `RESET_LABELS = False`
- `REVIEW_PER_GROUP = 30`
- `RANDOM_SEED = 42`

Keep `LABEL_ROW_LIMIT = None` to process all eligible articles.

Set `RESET_LABELS = True` only when you intentionally want to delete and regenerate the labelling table and view. Review existing work before resetting.

## 8. Run order

1. Complete Stage 03 — News Data Preprocessing.
2. Complete Stage 04 — Data Validation & Quality Assessment.
3. Connect to the same PostgreSQL database.
4. Run this notebook.
5. Complete the generated human-review CSV.
6. Rerun the human-review evaluation and final-view sections.
7. Confirm that `articles_labeled` exists before proceeding.

**Next stage:** Stage 06 — Feature Engineering, which uses `articles_labeled` to create model-ready features and evaluate classification experiments.
