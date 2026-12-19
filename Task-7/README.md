# Stage 07 — Model Training & Evaluation

## Overview

Stage 07 trains and evaluates machine learning models to classify news articles into their respective categories.

It uses the engineered features created in Stage 06 and the labelled article data from Stage 05.

The main classification algorithm is **Support Vector Machine (SVM)**, implemented using `LinearSVC`.

### Objectives

- Train an SVM classifier using numeric and text features.
- Tune the SVM hyperparameter `C` using cross-validation.
- Evaluate the model using accuracy, balanced accuracy, and macro-F1.
- Compare SVM with Decision Tree, RBF-kernel SVM, and LazyPredict.
- Evaluate performance against both automatically labelled and human-verified articles.
- Save the trained SVM model and model comparison results.

## Pipeline Integration

Stage 07 uses the outputs of the previous stages:

| Previous Stage | Required Input |
|---|---|
| Stage 05 — EDA & Labelling | `articles_labeled` PostgreSQL view |
| Stage 06 — Feature Engineering | `article_features` PostgreSQL table |
| Stage 07 — Model Training | Trains and evaluates classification models |

**Important:** Stage 07 requires Stage 06 to be completed in the same PostgreSQL database.

## Input Data

### PostgreSQL sources

- `article_features`: numeric engineered features, article IDs, categories, human-verification status, and existing data splits.
- `articles_labeled`: article titles, article content, and domain information.

The notebook preserves the existing Stage 06 train/test/human split.

| Split | Purpose |
|---|---|
| Train | Model training |
| Test | Evaluation against weak labels |
| Human | Evaluation against human-verified labels |

Human-verified records are kept out of model training.

## Feature Preparation

The notebook builds three feature groups:

1. **Numeric features:** Existing engineered features, with missing values imputed using the median and values standardised.
2. **Title TF-IDF:** Text features extracted from article headlines.
3. **Article Text TF-IDF:** Text features extracted from article content.

Title and article text use unigram and bigram TF-IDF features.

All transformers are fitted using training data only to prevent data leakage.

## Model Training

### Main model — Linear SVM

The primary model is `LinearSVC`.

- Tests multiple values of `C`.
- Uses 3-fold GroupKFold cross-validation on training data.
- Selects the best `C` using macro-F1.
- Trains the final model using all training rows.

### Comparison models

| Model | Purpose |
|---|---|
| LinearSVC | Main classification model |
| SVM with RBF kernel | Tests nonlinear classification |
| Decision Tree | Compares tree-based classification |
| LazyPredict | Screens approximately 25 classifiers |
| DummyClassifier | Baseline using the most frequent category |

For the Decision Tree, RBF SVM, and LazyPredict comparisons, the notebook creates a dense feature representation using the 300 most category-related words and numeric features.

LazyPredict is optional and can be skipped by setting `RUN_LAZY = False`.

## Evaluation

The notebook evaluates models using:

- Accuracy
- Balanced accuracy
- Macro-F1
- Confusion matrices
- Per-category precision, recall, and F1
- Confidence-gap analysis
- Feature-group ablation
- Learning curves
- Model training time

Two evaluation perspectives are maintained:

- **Weak-label test evaluation:** Measures agreement with the automatically generated labels.
- **Human-verified evaluation:** Measures performance against labels reviewed by a person. This is the more reliable evaluation of actual classification quality.

## Outputs

All generated files are saved in:

`outputs/07_model_training/`

### Model and evaluation files

- `svm_model.joblib`
- `model_comparison.csv`
- `classification_report_svm.csv`
- `svm_top_words.csv`
- `lazypredict_leaderboard.csv` (when LazyPredict runs)
- `model_training_summary.json`

### Visualisations

- `07_01_class_balance.png`
- `07_02_tune_C.png`
- `07_03_confusion_test.png`
- `07_03_confusion_human.png` (when human-verified data exists)
- `07_04_per_class.png`
- `07_05_top_words.png`
- `07_06_confidence.png`
- `07_07_ablation.png`
- `07_08_learning_curve.png`
- `07_09_tree_depth.png`
- `07_10_tree_importance.png`
- `07_11_model_comparison.png`
- `07_12_lazypredict.png` (when LazyPredict runs)

### PostgreSQL output

The notebook creates and populates:

- `model_leaderboard`

This table stores model names, model families, training times, evaluation metrics, and comparison notes.

**Note:** The notebook drops and recreates `model_leaderboard` when it runs. Existing contents of that table will be replaced.

## Configuration

Important settings that can be adjusted:

| Setting | Default | Purpose |
|---|---:|---|
| `TEXT_CHARS` | 3,000 | Maximum article-text characters |
| `TITLE_TFIDF` | 5,000 | Maximum title TF-IDF features |
| `BODY_TFIDF` | 15,000 | Maximum article-text TF-IDF features |
| `TUNE_ROWS` | 40,000 | Maximum rows used for SVM tuning |
| `DENSE_WORDS` | 300 | Words retained for dense comparison models |
| `RBF_ROWS` | 15,000 | Maximum RBF SVM training rows |
| `LAZY_ROWS` | 4,000 | Maximum LazyPredict training rows |
| `RUN_LAZY` | True | Enables or skips LazyPredict |
| `MIN_CLASS_ROWS` | 30 | Minimum training records per category |
| `SEED` | 42 | Random seed |

## Database Configuration

The notebook searches for the PostgreSQL connection string in this order:

1. `DB_DSN` environment variable.
2. `dsn.txt` in the current directory.
3. `scraping/dsn.txt`.
4. `../scraping/dsn.txt`.

Do not commit database credentials to the repository.

## Execution

Run the stages in order:

1. Complete Stage 01 — News Scraping & Data Collection.
2. Complete Stage 02 — Tools Setup & Environment Check.
3. Complete Stage 03 — News Data Preprocessing.
4. Complete Stage 04 — Data Validation & Quality Assessment.
5. Complete Stage 05 — EDA & Labelling.
6. Complete Stage 06 — Feature Engineering.
7. Configure the PostgreSQL connection.
8. Install the required dependencies.
9. Run `07_model_training.ipynb`.

After execution, check the generated model, evaluation files, and PostgreSQL `model_leaderboard` table.

## Limitations and Future Improvements

- Automatically generated labels may contain classification errors.
- Human-verified evaluation depends on the availability of reviewed records from Stage 05.
- The modelling sample and per-domain limits can affect generalisation.
- RBF SVM and LazyPredict use reduced datasets to manage computational cost.
- More human-reviewed data and larger training samples can improve future evaluation.

## Next Step

Use the trained model for future news-category prediction and evaluate its performance on new, unseen articles.
