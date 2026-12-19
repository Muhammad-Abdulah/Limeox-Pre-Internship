# Stage 04 – Data Validation & Quality Assessment

## 1. Overview

Stage 04 performs data validation and quality assessment on the preprocessed news articles generated in Stage 03.

The purpose of this stage is to evaluate each article against documented validation rules, identify data-quality problems, detect duplicate records, and assign an appropriate validation decision.

Unlike Stage 03, this stage does not clean or modify article content. It preserves the preprocessed data and records validation results separately for transparency and auditing.

**Input:** PostgreSQL table `articles_preprocessed`

**Main outputs:**
- `article_decisions`
- `validation_issues`
- `articles_checked`
- `articles_clean`
- `articles_warning`
- `articles_quarantine`

## 2. Objectives

- Verify the database schema before applying validation rules.
- Check required and optional article fields.
- Validate article URLs and domain consistency.
- Identify missing, invalid or suspicious publication dates.
- Detect empty, unusually short and excessively long content.
- Identify possible extraction-error pages.
- Detect duplicate URLs and duplicate article content.
- Identify repeated headlines from the same domain.
- Assign validation decisions to individual articles.
- Maintain an issue log for audit and review.
- Generate dataset-level and source-level quality reports.

## 3. Tools and Technologies

| Technology | Purpose |
|---|---|
| Python 3 | Validation logic and processing |
| PostgreSQL | Stores preprocessing and validation results |
| psycopg2 | PostgreSQL database connectivity |
| pandas | Data analysis and reporting |
| NumPy | Numerical operations |
| Matplotlib | Quality visualizations |
| Python Regular Expressions | URL and text pattern checks |
| Jupyter Notebook | Interactive execution |

## 4. Database Configuration

The notebook connects to the same PostgreSQL database used in Stages 01–03.

The database connection string is loaded in the following priority:

1. `DB_DSN` environment variable.
2. `dsn.txt` in the current directory.
3. `scraping/dsn.txt`.
4. `../scraping/dsn.txt`.

Example:

```text
postgresql://postgres:PASSWORD@localhost:5432/news
```

The notebook sets the database session timezone to UTC.

Database credentials should remain private and must not be committed to GitHub.

## 5. Input Data Contract

The notebook validates the structure of the `articles_preprocessed` table before applying article-level rules.

### Required columns

- `news_url_clean`
- `title_clean`
- `content_clean`

### Optional columns

- `published_at_utc`
- `author_clean`
- `domain`
- `scraped_at_utc`

Missing required columns generate schema errors and stop the validation process. Missing optional columns are reported as informational issues.

## 6. Validation Rules

The notebook defines documented validation rules with unique IDs, severity levels and descriptions.

### 6.1 Required Field Validation

Checks whether essential article fields are available:

- Article URL.
- Article title.
- Article content.

Missing or empty required fields are classified as errors.

### 6.2 URL and Domain Validation

Checks:

- Whether URLs use HTTP or HTTPS.
- Whether a valid hostname is present.
- Whether the stored domain matches the URL hostname.
- Whether the URL appears to reference a non-article page, such as a category, tag, author, gallery or login page.

### 6.3 Publication Date Validation

Checks publication date statuses generated during Stage 03:

- Missing publication date.
- Publication date before 2000.
- Publication date outside the supported range.
- Publication date later than the scraping date.
- Publication date occurring on the same day as scraping.

These conditions receive the severity defined in the validation rules.

### 6.4 Content Quality Validation

Checks for:

- Empty article content.
- Articles shorter than the configured warning threshold.
- Content exceeding 100,000 characters.
- Possible extraction-error pages, including CAPTCHA, access-denied and JavaScript-blocking messages.

The default minimum content warning threshold is 500 characters.

### 6.5 Author Validation

Author information is optional. Missing authors are recorded as informational issues and do not automatically cause an article to be rejected.

### 6.6 Source Domain Review

The notebook maintains a configurable review list for domains that may not represent typical news sources.

The default review list includes:

- `quran.com`
- `brighteon.com`

Articles from these domains receive a warning rather than automatic quarantine.

## 7. Validation Decisions

Each article receives one of three dispositions.

| Decision | Meaning |
|---|---|
| `ACCEPT` | No warning or error rules were triggered. |
| `WARNING` | One or more warning rules were triggered, but no errors were found. |
| `QUARANTINE` | At least one error rule was triggered. |

Informational issues do not change the article's decision.

Quarantined articles are retained in the database for auditing. They are not physically deleted.

## 8. Duplicate Detection

Duplicate detection is performed using PostgreSQL queries because these checks require comparing records across the complete dataset.

Three duplicate rules are implemented:

| Rule | Condition | Decision |
|---|---|---|
| `DUP_001` | Same cleaned URL as an earlier article | QUARANTINE |
| `DUP_002` | Same content hash as an earlier article | QUARANTINE |
| `DUP_003` | Same domain and headline, but different content | WARNING |

The first occurrence is retained, while later matching records are flagged.

For matching headlines with different content, a warning is used because the article may represent an updated version of an earlier story.

Duplicate issues are stored in the validation issue log.

## 9. Unit Testing

Before processing the full dataset, the notebook executes assertions to test the validation functions.

The tests cover:

- Valid and invalid URLs.
- Missing required fields.
- Missing optional author information.
- Short headlines and content.
- Content extraction-error patterns.
- Oversized content.
- Publication date conditions.
- Domain inconsistencies.
- Non-article URL patterns.
- Schema validation.

The notebook prints `All unit tests passed.` when the assertions complete successfully.

## 10. Chunk-Based Validation

The dataset is processed in batches rather than loading all article content into Python memory.

Default settings:

| Parameter | Default | Purpose |
|---|---:|---|
| `CHUNK` | 20,000 | Records processed per batch |
| `ROW_LIMIT` | `None` | Optional limit for trial runs |
| `RESET` | `False` | Controls resetting validation outputs |
| `MIN_TITLE_CHARS` | 8 | Minimum title length before warning |
| `MIN_CONTENT_WARN` | 500 | Minimum content length before warning |
| `EXPORT_FULL_CSV` | `False` | Controls full accepted-data export |

The validation process:

1. Finds the last article already processed.
2. Retrieves the next batch of preprocessed records.
3. Applies row-level validation rules.
4. Generates article decisions and issue records.
5. Saves results in PostgreSQL.
6. Commits each batch.
7. Continues until all eligible records are checked.

The process supports resuming after interruption.

Duplicate detection is performed separately after all row-level records have been checked. For a complete duplicate analysis, `ROW_LIMIT` must be set to `None`.

## 11. Database Outputs

### `article_decisions`

Stores one validation decision per article.

Main fields:

- `article_id`
- `disposition`
- `issue_codes`

### `validation_issues`

Stores individual validation problems.

Main fields:

- `article_id`
- `rule_id`
- `severity`
- `field`

### Generated Views

| View | Description |
|---|---|
| `articles_checked` | All preprocessed articles with their validation decisions. |
| `articles_clean` | Articles classified as ACCEPT. |
| `articles_warning` | Articles classified as WARNING. |
| `articles_quarantine` | Articles classified as QUARANTINE. |

These views provide separate access to records according to their validation outcome.

## 12. Quality Assessment and Reporting

After validation, the notebook generates several quality summaries.

### Overall validation results

Displays the number and percentage of articles in each disposition.

### Rule-level issue statistics

Reports:

- Validation rule ID.
- Severity.
- Total issue count.
- Number of distinct affected articles.
- Description of each rule.

An article can trigger multiple rules, so the number of issues may be greater than the number of affected articles.

### Field completeness

Measures the percentage of records with:

- Available titles.
- Available content.
- Available authors.
- Available publication dates.

### Collection-method quality

Compares acceptance, warning and quarantine percentages across collection methods.

### Source-level quality

Analyses domains with at least 500 articles and reports:

- Article count.
- Quarantine percentage.
- Warning percentage.
- Missing publication-date percentage.
- Missing author percentage.
- Average article character count.

## 13. Generated Files

The notebook saves its reporting outputs under:

```text
outputs/
└── 04_validation/
    ├── validation_summary.json
    ├── issues_by_rule.csv
    ├── source_quality.csv
    ├── rules.csv
    ├── quality_overview.png
    ├── news_clean_sample.csv
    ├── news_warning_sample.csv
    └── news_quarantine_list.csv
```

### Output descriptions

- `validation_summary.json`: Overall validation counts, issue statistics, completeness percentages and settings.
- `issues_by_rule.csv`: Validation issue counts grouped by rule and severity.
- `source_quality.csv`: Quality statistics grouped by source domain.
- `rules.csv`: Documented validation rules and their meanings.
- `quality_overview.png`: Charts showing article decisions, affected articles by rule and article-length distribution.
- `news_clean_sample.csv`: Sample of accepted articles.
- `news_warning_sample.csv`: Sample of warning articles with issue codes.
- `news_quarantine_list.csv`: Quarantined article IDs, URLs, domains and issue codes.

The accepted and warning sample exports contain every 100th matching article. The quarantine list exports all quarantined records.

A complete accepted-articles CSV is optional and is generated only when `EXPORT_FULL_CSV = True`.

The complete article records and validation decisions remain stored in PostgreSQL.

## 14. Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open:

```text
04_validation_quality.ipynb
```

Execute the notebook cells sequentially.

Ensure that:

- PostgreSQL is running.
- The database connection points to the same database used in Stage 03.
- The `articles_preprocessed` table exists.
- Unit tests pass.
- All records have been checked before running full duplicate detection.

## 15. Important Implementation Notes

- The original raw and preprocessed article tables are preserved.
- Validation results are stored separately.
- Quarantined articles are not deleted.
- Validation thresholds are configurable and represent quality-assessment decisions, not absolute proof that an article is invalid.
- Articles collected through the CC-NEWS method may have fallback crawl dates rather than actual publication dates. Date-related analysis for these records should therefore be interpreted carefully.
- A successful validation run does not guarantee that every accepted article is factually correct or suitable for every downstream task.

## 16. Next Stage

**Stage 05 – Exploratory Data Analysis (EDA) and Labelling**

The next stage uses the validated article records to explore dataset distributions, identify category patterns and prepare data for the subsequent machine learning workflow.

The `articles_clean` view provides the accepted records for downstream analysis, while warning records remain available for review.
