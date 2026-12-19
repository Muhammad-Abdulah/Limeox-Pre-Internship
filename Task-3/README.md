# Stage 03 – News Data Preprocessing

## 1. Overview

Stage 03 performs data preprocessing on the raw news articles collected during Stage 01.

The objective is to transform the collected data into a consistent and structured format suitable for quality validation and subsequent machine learning tasks.

The preprocessing process uses Python and PostgreSQL to clean article text, standardise URLs, normalise publication dates, handle author information, and generate text-related features.

**An important design principle:** The original `articles` table is never modified. All preprocessing results are stored in a separate table named `articles_preprocessed`.

### Input and Output

| Component | Description |
|---|---|
| Input table | `articles` |
| Output table | `articles_preprocessed` |
| Database | PostgreSQL |
| Processing method | Chunk-based processing |
| Default chunk size | 5,000 records |
| Output directory | `outputs/03_preprocessing/` |

## 2. Objectives

- Inspect the raw database records before preprocessing.
- Standardise article titles, author information and content.
- Decode HTML entities and normalise Unicode characters.
- Remove hidden characters, unnecessary whitespace and common boilerplate.
- Normalise article URLs and remove tracking parameters.
- Standardise publication timestamps using UTC.
- Preserve original publication timestamps for traceability.
- Generate character counts, word counts and content hashes.
- Process large datasets efficiently using chunks.
- Support resumable processing without unnecessarily repeating completed records.
- Generate before-and-after summaries for reviewing preprocessing results.

## 3. Tools and Technologies

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| PostgreSQL | Raw and preprocessed article storage |
| psycopg2 | PostgreSQL database connectivity |
| pandas | Data inspection and reporting |
| NumPy | Numerical support |
| Jupyter Notebook | Interactive preprocessing workflow |
| hashlib | MD5 content fingerprint generation |
| Python Regular Expressions | Text cleaning and pattern matching |

## 4. Database Configuration

The notebook connects to PostgreSQL using a database connection string (DSN).

The connection string is loaded in the following order:

1. `DB_DSN` environment variable.
2. `dsn.txt` in the current directory.
3. `scraping/dsn.txt`.
4. `../scraping/dsn.txt`.

Example:

```text
postgresql://postgres:PASSWORD@localhost:5432/news
```

The notebook also sets the database session timezone to UTC.

The active database name, server port and raw article count are displayed to verify that the correct database is being used.

**Security:** Database credentials must remain private. The DSN file should not be committed to GitHub.

## 5. Preprocessing Workflow

### 5.1 Raw Data Inspection

Before applying cleaning operations, the notebook inspects sample records from the `articles` table.

It checks:

- Article IDs, domains and headlines.
- Content length.
- Author information.
- Publication timestamps.
- Collection methods.
- Missing authors and publication dates.
- HTML entities in headlines and content.
- Tracking parameters in URLs.

The complete raw-data profiling is handled separately in Stage 01.

### 5.2 Text Cleaning and Standardisation

Dedicated cleaning functions are applied to different fields.

**Headline cleaning:**
- Decode HTML entities.
- Normalise Unicode using NFC.
- Remove hidden and control characters.
- Replace unnecessary line breaks and whitespace.
- Produce consistent single-line text.

**Content cleaning:**
- Decode HTML entities.
- Normalise Unicode.
- Remove hidden characters.
- Standardise line spacing.
- Remove short boilerplate lines associated with copyright notices, cookie messages, newsletters and sharing prompts.
- Preserve meaningful article paragraphs.

### 5.3 Author Cleaning

Author information is optional.

The preprocessing function:

- Removes prefixes such as `By`, `Written by` and `Author`.
- Normalises whitespace.
- Rejects empty values.
- Rejects suspicious values containing URLs or email addresses.
- Rejects excessively long author strings.

Invalid or unavailable author values are stored as `NULL`.

### 5.4 URL Normalisation

Article URLs are standardised to reduce unnecessary URL variations.

The process:

- Converts URL schemes and hostnames to lowercase.
- Removes URL fragments.
- Removes common tracking parameters, including `utm_*`, `fbclid`, `gclid` and related parameters.
- Removes trailing slashes from URL paths where applicable.
- Preserves meaningful query parameters.

The cleaned URL is stored in `news_url_clean`.

### 5.5 Publication Date Processing

Publication timestamps are handled using UTC.

The original publication timestamp is retained in `published_raw`, while the standardised timestamp is stored in `published_at_utc`.

The notebook identifies the following date conditions:

| Date status | Description |
|---|---|
| `ok` | Publication date is considered valid. |
| `missing` | Publication date is unavailable. |
| `before_2000` | Publication date is earlier than 2000. |
| `out_of_range` | Publication date falls outside the supported range. |
| `after_scrape` | Publication date is more than one day after the scraping timestamp. |

Dates that do not meet the accepted conditions are set to `NULL` in `published_at_utc`. Their original values remain available in `published_raw`.

### 5.6 Content Length and Extraction Handling

The notebook calculates:

- Original character count (`raw_char_count`).
- Cleaned character count (`char_count`).
- Cleaned word count (`word_count`).

A content length greater than 100,000 characters is treated as a possible extraction failure.

For these records:

- Only the first 2,000 characters are retained as a preview.
- The content status is marked `too_long`.
- A content hash is not generated.

Empty cleaned content is marked `empty`.

These statuses describe preprocessing outcomes. They do not determine whether an article should be accepted or rejected.

### 5.7 Content Hash Generation

An MD5 fingerprint is generated from the cleaned article text.

Before hashing, text is:

- Converted to lowercase using case folding.
- Normalised by collapsing whitespace.

The resulting `content_hash` supports exact text-duplicate detection in Stage 04.

## 6. Unit Testing

Before processing the full dataset, the notebook executes unit tests using small sample records.

The tests verify:

- HTML and hidden-character cleaning.
- URL normalisation.
- Author cleaning.
- Boilerplate removal.
- Content hash consistency.
- Publication date classification.
- Handling of unusually long content.
- Handling of empty content.

The pipeline should proceed only after the unit tests pass.

## 7. Chunk-Based Database Processing

Processing the complete news dataset in one operation would require substantial memory and database resources.

Therefore, records are processed in batches of 5,000 by default.

The pipeline:

1. Finds the highest processed article ID in `articles_preprocessed`.
2. Retrieves the next unprocessed records from `articles`.
3. Applies the preprocessing functions.
4. Inserts cleaned records into PostgreSQL.
5. Commits each batch.
6. Continues until the available records have been processed.

The `ON CONFLICT DO NOTHING` insertion strategy prevents already-existing article IDs from being inserted again.

This makes the pipeline resumable after interruptions.

### Configuration Parameters

| Parameter | Default | Purpose |
|---|---:|---|
| `CHUNK` | 5,000 | Records processed per batch |
| `ROW_LIMIT` | `None` | Optional processing limit for trials |
| `RESET` | `False` | Controls whether stage output is reset |
| `TOO_LONG_CHARS` | 100,000 | Maximum normal content length |
| `PREVIEW_CHARS` | 2,000 | Preview length for oversized content |

For an initial trial, the notebook supports setting `ROW_LIMIT = 20000` and `RESET = True`.

For full processing, use `ROW_LIMIT = None` and `RESET = False`.

**Caution:** Setting `RESET = True` also drops the listed Stage 04 validation tables and views. Use it carefully.

## 8. Output Database Structure

The cleaned records are stored in `articles_preprocessed`.

| Column | Description |
|---|---|
| `article_id` | Original article ID; primary key |
| `method` | Original collection method |
| `news_url_clean` | Normalised article URL |
| `domain` | Standardised domain |
| `title_clean` | Cleaned headline |
| `author_clean` | Cleaned author |
| `published_raw` | Original publication timestamp |
| `published_at_utc` | Validated and standardised publication timestamp |
| `scraped_at_utc` | Original scraping timestamp |
| `content_clean` | Cleaned article content |
| `raw_char_count` | Original content character count |
| `char_count` | Cleaned content character count |
| `word_count` | Cleaned content word count |
| `content_hash` | Text fingerprint for duplicate detection |
| `boilerplate_lines` | Number of removed boilerplate lines |
| `date_status` | Publication date processing status |
| `content_status` | Content processing status |

Two indexes are created:

- `ix_prep_url` on `news_url_clean`.
- `ix_prep_hash` on `content_hash`.

These indexes support faster duplicate-related checks during Stage 04.

## 9. Verification and Reporting

After processing, the notebook compares the total number of raw articles with the total number of preprocessed records.

For a full run, the counts should match.

It also generates a before-and-after report containing:

- Publication date status counts.
- Oversized and empty content counts.
- Articles with removed boilerplate.
- Total boilerplate lines removed.
- Missing author counts after
