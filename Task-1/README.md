# News Scraping & Common Crawl Pipeline

An asynchronous news ingestion system built with **Python, PostgreSQL, HTTP/2, Playwright, and Trafilatura**.

Combines live news scraping and Common Crawl archive processing into one resumable pipeline, with PostgreSQL managing processing states and progress.

## Architecture

### 1. Live News Scraper (`scraper.py`)

A four-tier asynchronous scraping pipeline:

| Tier | Stage | Description |
|---|---|---|
| 0 | Check | Validates domains and robots.txt permissions. |
| 1 | Discover | Collects article URLs from sitemaps and RSS feeds. |
| 2 | Fetch | Downloads pages using HTTP/2 and extracts content. |
| 3 | Render | Uses Playwright for JavaScript-dependent pages. |

**Features:** Concurrent scraping, domain rate limiting, robots.txt compliance, automatic backoff, metadata extraction, quality filtering, and resumable processing.

### 2. Common Crawl Loader (`cc_news.py`)

Processes public Common Crawl CC-NEWS WARC archives without contacting live websites.

**Features:** Streaming archive processing, article extraction, English-language filtering, timestamp recovery, domain discovery, resumable execution, and parallel sharding.

Discovered domains can be promoted to the live scraper:

    python scraper.py promote 300

## Key Engineering Features

- **Resumability:** PostgreSQL-based pipeline state management.
- **Concurrency:** `FOR UPDATE SKIP LOCKED` for safe parallel processing.
- **Politeness:** Per-domain rate limits and request delays.
- **Fault Tolerance:** Exponential cooldown for blocked and rate-limited domains.
- **Scalability:** Configurable workers and horizontal sharding.

## Installation

**Requirements:** Python, PostgreSQL.

Install dependencies:

    pip install -r requirements.txt

Install Chromium:

    playwright install chromium

Configure the database using `DB_DSN`.

Default connection:

    postgresql://postgres:postgres@localhost:5432/news

## Configuration

| Variable | Default | Description |
|---|---|---|
| `DB_DSN` | Local PostgreSQL | Database connection |
| `CONCURRENCY` | 60 | Total concurrent requests |
| `PER_DOMAIN` | 2 | Requests per domain |
| `DOMAIN_DELAY` | 1.0 | Minimum request delay |
| `RENDER_WORKERS` | 4 | Browser workers |
| `RESPECT_ROBOTS` | 1 | Robots.txt enforcement |
| `MAX_URLS_PER_SOURCE` | 20000 | Maximum URLs per source |
| `FETCH_SHARD` | 0/1 | Fetch worker shard |
| `PROXY_FILE` | proxies.txt | Optional proxy list |

## Usage

### Live Scraper

    python scraper.py init
    python scraper.py load sources.txt
    python scraper.py check
    python scraper.py discover
    python scraper.py fetch
    python scraper.py render
    python scraper.py stats

### Parallel Fetching

    FETCH_SHARD=0/2 python scraper.py fetch
    FETCH_SHARD=1/2 python scraper.py fetch

### Common Crawl

    python cc_news.py 2026 09
    python cc_news.py 2026 09 --max 5
    python cc_news.py 2026 09 --domains

Parallel processing:

    python cc_news.py 2026 09 --shard 0/4
    python cc_news.py 2026 09 --shard 1/4

## Project Structure

    Task-1/
    ├── scraper.py
    ├── cc_news.py
    ├── requirements.txt
    └── README.md

## Technology Stack

Python · PostgreSQL · asyncpg · HTTPX · HTTP/2 · Playwright · Trafilatura · lxml · Common Crawl · WARC
