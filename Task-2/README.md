# News Data Preprocessing Pipeline

A scalable, memory-efficient news preprocessing pipeline built with **Python, Pandas, Multiprocessing, and SQLite**.

Designed to transform raw news articles collected by the scraping pipeline into clean, deduplicated, and ML-ready datasets.

## Pipeline Overview

The preprocessing pipeline performs the following stages:

| Stage | Process | Description |
|---|---|---|
| 1 | Text Cleaning | Removes HTML, URLs, emails, boilerplate, and unwanted formatting. |
| 2 | Normalization | Standardizes headlines, text, authors, and domains. |
| 3 | Validation | Filters incomplete and invalid records. |
| 4 | Quality Filtering | Removes short articles and applies an English-language heuristic. |
| 5 | Metadata Processing | Normalizes publication timestamps and extracts publication years. |
| 6 | Feature Engineering | Generates combined text, word counts, and content fingerprints. |
| 7 | Deduplication | Removes duplicate URLs and article content using persistent SQLite storage. |
| 8 | Export | Generates a cleaned CSV dataset ready for machine learning. |

## Key Features

- **Efficient Processing:** Reads large CSV files in configurable chunks.
- **Multiprocessing:** Distributes preprocessing across CPU workers.
- **Memory Management:** Avoids loading the complete dataset into RAM.
- **Deduplication:** Uses URL uniqueness and SHA-256 content fingerprints.
- **Quality Control:** Filters low-quality and non-English articles.
- **ML-Ready Output:** Generates cleaned text and structured metadata.
- **Persistent State:** SQLite maintains deduplication records across restarts.

## Installation

**Requirements:** Python 3.10+

Install dependencies:

    pip install -r requirements.txt

## Input Dataset

The pipeline expects a CSV file named `articles_full.csv`, exported from the news scraping pipeline.

Expected columns:

- `url`
- `headline`
- `content`
- `domain`
- `author`
- `published_at`

An `id` column is also retained when available.

## Usage

Run the preprocessing pipeline:

    python preprocess.py

The pipeline automatically processes the input in chunks, cleans records, removes duplicates, and exports the results.

## Configuration

The following parameters can be adjusted in `preprocess.py`:

| Parameter | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 50,000 | Records processed per chunk |
| `MIN_WORDS` | 50 | Minimum article word count |
| `MAX_WORDS` | 3,000 | Maximum retained article words |
| `MIN_LATIN_RATIO` | 0.60 | Minimum Latin-letter ratio |
| `WORKERS` | CPU cores - 1 | Parallel processing workers |

## Output

| File | Description |
|---|---|
| `articles_clean.csv` | Cleaned and deduplicated dataset |
| `preprocessing_state.sqlite3` | Persistent deduplication database |

The cleaned dataset includes article identifiers, URLs, domains, authors, publication dates, headlines, content, word counts, and combined text features.

## Project Structure

    Task-2/
    ├── preprocess.py
    ├── requirements.txt
    └── README.md

## Technology Stack

Python · Pandas · Multiprocessing · SQLite · tqdm · Regular Expressions · SHA-256

---

**Designed for efficient, scalable, and ML-ready news data preparation.**
