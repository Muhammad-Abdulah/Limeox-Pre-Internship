
import re
import html
import sqlite3
import hashlib
import unicodedata
from pathlib import Path
from urllib.parse import urlparse
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm


# ===================== CONFIGURATION =====================

INPUT_FILE = "articles_full.csv"
OUTPUT_FILE = "articles_clean.csv"
STATE_DB = "preprocessing_state.sqlite3"

CHUNK_SIZE = 50_000
MIN_WORDS = 50
MAX_WORDS = 3000
MIN_HEADLINE_LENGTH = 6
MIN_LATIN_RATIO = 0.60

WORKERS = max(1, cpu_count() - 1)

OUTPUT_COLUMNS = [
    "id", "url", "domain", "author", "published_at",
    "pub_year", "headline", "content", "text", "word_count"
]


# ===================== TEXT CLEANING =====================

PUNCT = {
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
    "\u2026": "...", "\u00a0": " "
}

PUNCT_RE = re.compile("|".join(map(re.escape, PUNCT)))
TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"\S+@\S+")
WS_RE = re.compile(r"\s+")

BOILER_RE = re.compile(
    r"subscribe to .*?newsletter|"
    r"sign up for .*?|"
    r"follow us on .*?|"
    r"click here|"
    r"all rights reserved|"
    r"read more:?|"
    r"advertisement|"
    r"cookie policy",
    re.I
)


def clean_text(series):
    """Normalize and clean HTML, URLs, and unwanted text."""

    series = series.fillna("").astype(str)

    series = series.map(html.unescape)

    series = series.map(
        lambda x: unicodedata.normalize("NFKC", x)
    )

    series = series.str.replace(TAG_RE, " ", regex=True)
    series = series.str.replace(URL_RE, " ", regex=True)
    series = series.str.replace(EMAIL_RE, " ", regex=True)

    series = series.str.replace(
        PUNCT_RE,
        lambda m: PUNCT[m.group(0)],
        regex=True
    )

    series = series.str.replace(BOILER_RE, " ", regex=True)

    return (
        series.str.replace(WS_RE, " ", regex=True)
        .str.strip()
    )


def clean_headline(series):
    """Clean headlines and remove common website suffixes."""

    series = clean_text(series)

    return series.str.replace(
        r"\s+[-|–]\s+[^-|]{3,}$",
        "",
        regex=True
    )


def extract_domain(url):
    """Extract a normalized domain from a URL."""

    try:
        domain = urlparse(str(url)).hostname or ""
        domain = domain.lower()

        if domain.startswith("www."):
            domain = domain[4:]

        return domain

    except (ValueError, AttributeError):
        return ""


# ===================== CHUNK PROCESSING =====================

def process_chunk(chunk):
    """Clean, validate, filter, and generate ML features."""

    input_count = len(chunk)

    # Required fields
    chunk = chunk.dropna(subset=["url", "content"]).copy()

    chunk["url"] = chunk["url"].astype(str).str.strip()
    chunk = chunk[chunk["url"] != ""]

    # Normalize text
    chunk["headline"] = clean_headline(chunk["headline"])
    chunk["content"] = clean_text(chunk["content"])
    chunk["author"] = clean_text(chunk["author"])

    chunk["author"] = chunk["author"].replace("", "Unknown")

    # Normalize domains and recover missing values
    chunk["domain"] = (
        chunk["domain"].fillna("").astype(str)
        .str.lower()
        .str.replace(r"^www\.", "", regex=True)
    )

    missing_domain = chunk["domain"].eq("")

    chunk.loc[missing_domain, "domain"] = (
        chunk.loc[missing_domain, "url"].map(extract_domain)
    )

    # Parse publication timestamps
    dates = pd.to_datetime(
        chunk["published_at"],
        errors="coerce",
        utc=True
    )

    # Quality filtering
    chunk["word_count"] = chunk["content"].str.split().str.len()

    chunk = chunk[
        (chunk["word_count"] >= MIN_WORDS) &
        (chunk["headline"].str.len() >= MIN_HEADLINE_LENGTH) &
        (chunk["domain"] != "")
    ].copy()

    # English-language heuristic
    latin_letters = chunk["content"].str.count(r"[A-Za-z]")
    all_letters = chunk["content"].str.count(r"[^\W\d_]")

    latin_ratio = latin_letters / all_letters.clip(lower=1)

    chunk = chunk[latin_ratio >= MIN_LATIN_RATIO].copy()

    # Preserve original cleaned content for deduplication
    chunk["_hash"] = chunk["content"].map(
        lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()
    )

    # Limit content length for downstream ML tasks
    chunk["content"] = (
        chunk["content"]
        .str.split()
        .str[:MAX_WORDS]
        .str.join(" ")
    )

    chunk["word_count"] = chunk["content"].str.split().str.len()

    # Publication metadata
    chunk["published_at"] = dates.loc[chunk.index].map(
        lambda x: x.isoformat() if pd.notna(x) else None
    )

    chunk["pub_year"] = dates.loc[chunk.index].dt.year.map(
        lambda x: int(x) if pd.notna(x) else None
    )

    # Combined ML-ready text
    chunk["text"] = chunk["headline"] + ". " + chunk["content"]

    return chunk, input_count


# ===================== PERSISTENT DEDUPLICATION =====================

def initialize_database(conn):
    """Create disk-backed deduplication storage."""

    conn.execute("""
        CREATE TABLE IF NOT EXISTS cleaned_articles (
            id TEXT,
            url TEXT UNIQUE,
            domain TEXT,
            author TEXT,
            published_at TEXT,
            pub_year INTEGER,
            headline TEXT,
            content TEXT,
            text TEXT,
            word_count INTEGER,
            content_hash TEXT UNIQUE
        )
    """)

    conn.commit()


def save_chunk(conn, chunk):
    """Insert only unique URLs and article contents."""

    columns = OUTPUT_COLUMNS + ["_hash"]

    records = []

    for row in chunk[columns].itertuples(index=False, name=None):

        records.append(tuple(
            None if pd.isna(value) else
            int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and pd.notna(value) and float(value).is_integer() else
            str(value) if not isinstance(value, str) else value
            for value in row
        ))

    cursor = conn.executemany(
        """
        INSERT OR IGNORE INTO cleaned_articles
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records
    )

    conn.commit()

    return cursor.rowcount


# ===================== CSV EXPORT =====================

def export_results(conn):
    """Export the cleaned database into CSV in batches."""

    cursor = conn.execute(
        f"""
        SELECT {", ".join(OUTPUT_COLUMNS)}
        FROM cleaned_articles
        ORDER BY rowid
        """
    )

    total = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as file:

        import csv

        writer = csv.writer(file)
        writer.writerow(OUTPUT_COLUMNS)

        while True:

            rows = cursor.fetchmany(10_000)

            if not rows:
                break

            writer.writerows(rows)
            total += len(rows)

    return total


# ===================== MAIN PIPELINE =====================

def main():

    input_path = Path(INPUT_FILE)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    required = {"url", "content"}

    # Check CSV columns
    columns = pd.read_csv(
        INPUT_FILE,
        nrows=0
    ).columns.tolist()

    missing = required - set(columns)

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {missing}"
        )

    # Optional metadata fields
    for field in ["id", "domain", "author", "published_at", "headline"]:
        if field not in columns:
            if field == "headline":
                raise ValueError("CSV must contain a headline column.")

            columns.append(field)

    print("\nStarting News Preprocessing")
    print(f"Input: {INPUT_FILE}")
    print(f"Workers: {WORKERS}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    conn = sqlite3.connect(STATE_DB)

    initialize_database(conn)

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=lambda c: c in columns,
        chunksize=CHUNK_SIZE,
        on_bad_lines="skip",
        low_memory=False
    )

    processed = 0
    inserted = 0

    try:

        with Pool(WORKERS) as pool:

            results = pool.imap(
                process_chunk,
                reader,
                chunksize=1
            )

            with tqdm(
                desc="Preprocessing",
                unit="rows",
                dynamic_ncols=True
            ) as progress:

                for chunk, input_count in results:

                    new_records = save_chunk(conn, chunk)

                    processed += input_count
                    inserted += new_records

                    progress.update(input_count)

                    progress.set_postfix(
                        retained=f"{inserted:,}"
                    )

    finally:
        conn.close()

    # Export all accumulated unique records
    conn = sqlite3.connect(STATE_DB)

    try:
        total = export_results(conn)
    finally:
        conn.close()

    print("\nPreprocessing Completed")
    print(f"Processed this run: {processed:,}")
    print(f"New unique articles: {inserted:,}")
    print(f"Total cleaned articles: {total:,}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Deduplication state: {STATE_DB}")


if __name__ == "__main__":
    main()
