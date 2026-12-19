
import pandas as pd
import numpy as np
import re
import warnings
from collections import Counter, defaultdict
from urllib.parse import urlparse
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ================= CONFIGURATION =================

FILE = "articles_clean.csv"
REPORT = "quality_report.txt"

CHUNK_SIZE = 200_000
SAMPLE_FRAC = 0.10

MIN_YEAR = 2000
MIN_WORDS = 50
MAX_WORDS = 3000

REQUIRED = [
    "url", "domain", "headline",
    "content", "published_at", "text"
]

# ================= TRACKING =================

total_rows = 0
missing = Counter()
duplicates = Counter()
issues = Counter()

seen = {
    "id": set(),
    "url": set(),
    "content": set(),
    "headline": set()
}

year_counts = Counter()
domain_counts = Counter()
domain_words = defaultdict(int)
word_counts = []

invalid_ids = 0
invalid_urls = 0
invalid_dates = 0
future_dates = 0
old_dates = 0
year_mismatches = 0
unknown_authors = 0
sampled_rows = 0

min_date = None
max_date = None

# ================= HELPER FUNCTIONS =================

def check_duplicates(series, name):
    values = series.astype(str).str.strip()
    values = values[values != ""]

    hashes = pd.util.hash_pandas_object(
        values, index=False
    )

    for value in hashes:
        value = int(value)

        if value in seen[name]:
            duplicates[name] += 1
        else:
            seen[name].add(value)


def valid_url(value):
    try:
        parsed = urlparse(str(value))
        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
        )
    except Exception:
        return False


def domain_matches(url, domain):
    try:
        host = urlparse(str(url)).hostname

        if not host or not domain:
            return False

        host = host.lower().removeprefix("www.")
        domain = str(domain).lower().removeprefix("www.")

        return host == domain or host.endswith("." + domain)
    except Exception:
        return False


# ================= CHUNK VALIDATION =================

def validate_chunk(df):
    global total_rows, invalid_ids, invalid_urls
    global invalid_dates, future_dates, old_dates
    global year_mismatches, unknown_authors
    global sampled_rows, min_date, max_date

    total_rows += len(df)

    # 1. Missing values
    for col in REQUIRED:
        missing[col] += int(
            (df[col].str.strip() == "").sum()
        )

    # 2. ID validation and duplicates
    if "id" in df.columns:
        ids = df["id"].str.strip()
        ids = ids[ids != ""]

        numeric = pd.to_numeric(ids, errors="coerce")
        invalid_ids += int(numeric.isna().sum())

        check_duplicates(ids, "id")

    # 3. Duplicate URLs, content and headlines
    for col in ["url", "content", "headline"]:
        check_duplicates(df[col], col)

    # 4. URL validation
    invalid_urls += sum(
        not valid_url(url)
        for url in df["url"]
        if url.strip()
    )

    # 5. Date validation
    dates = pd.to_datetime(
        df["published_at"], errors="coerce", utc=True
    )

    invalid_dates += int(dates.isna().sum())
    valid_dates = dates.dropna()

    if not valid_dates.empty:
        current_min = valid_dates.min()
        current_max = valid_dates.max()

        min_date = (
            current_min if min_date is None
            else min(min_date, current_min)
        )
        max_date = (
            current_max if max_date is None
            else max(max_date, current_max)
        )

        future_dates += int(
            (valid_dates > pd.Timestamp.now(tz="UTC")).sum()
        )

        old_dates += int(
            (valid_dates.dt.year < MIN_YEAR).sum()
        )

        year_counts.update(
            valid_dates.dt.year.value_counts().to_dict()
        )

    if "pub_year" in df.columns:
        years = pd.to_numeric(
            df["pub_year"], errors="coerce"
        )

        mismatch = (
            years.notna()
            & dates.notna()
            & (years != dates.dt.year)
        )

        year_mismatches += int(mismatch.sum())

    # 6. Author validation
    if "author" in df.columns:
        authors = df["author"].str.strip().str.lower()

        unknown_authors += int(
            authors.isin(["", "unknown", "none", "nan", "n/a"]).sum()
        )

    # 7. Word count validation
    actual_words = df["content"].str.split().str.len()
    word_counts.extend(actual_words.tolist())

    issues["Below minimum words"] += int(
        (actual_words < MIN_WORDS).sum()
    )
    issues["Above maximum words"] += int(
        (actual_words > MAX_WORDS).sum()
    )

    if "word_count" in df.columns:
        recorded = pd.to_numeric(
            df["word_count"], errors="coerce"
        )

        issues["Word count mismatches"] += int(
            (recorded.notna() & (recorded != actual_words)).sum()
        )

    # 8. Domain statistics
    for domain, words in zip(df["domain"], actual_words):
        domain = domain.strip().lower()

        if domain:
            domain_counts[domain] += 1
            domain_words[domain] += int(words)

    # 9. Sample-based text quality checks
    sample = df.sample(frac=SAMPLE_FRAC, random_state=42)
    sampled_rows += len(sample)

    for _, row in sample.iterrows():
        content = row["content"]
        headline = row["headline"]
        text = row["text"]

        if re.search(r"<[^>]+>", content):
            issues["HTML tags"] += 1

        if re.search(r"https?://\S+", content, re.I):
            issues["URLs in content"] += 1

        if re.search(
            r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", content
        ):
            issues["Email addresses"] += 1

        if re.search(
            r"subscribe to|sign up for our newsletter|"
            r"all rights reserved|click here to read more",
            content, re.I
        ):
            issues["Possible boilerplate"] += 1

        letters = re.findall(r"[A-Za-z]", content)
        all_letters = re.findall(r"[^\W\d_]", content)

        if all_letters and len(letters) / len(all_letters) < 0.60:
            issues["Low Latin character ratio"] += 1

        if letters:
            upper_ratio = sum(c.isupper() for c in letters) / len(letters)
            if upper_ratio > 0.80:
                issues["Mostly uppercase text"] += 1

        if re.search(r"(.)\1{5,}", content):
            issues["Repeated characters"] += 1

        if re.search(r"\b[A-Za-z]{40,}\b", content):
            issues["Unusually long words"] += 1

        expected_text = " ".join((headline + " " + content).split())

        if " ".join(text.split()) != expected_text:
            issues["Text column mismatch"] += 1

        if not domain_matches(row["url"], row["domain"]):
            issues["Domain and URL mismatch"] += 1


# ================= MAIN PROCESS =================

print("\nStarting dataset validation...\n")

try:
    reader = pd.read_csv(
        FILE,
        chunksize=CHUNK_SIZE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        encoding_errors="replace",
        on_bad_lines="warn"
    )

    first_chunk = next(reader)

except FileNotFoundError:
    raise SystemExit(f"ERROR: {FILE} not found.")

except StopIteration:
    raise SystemExit("ERROR: Dataset is empty.")

missing_columns = [
    col for col in REQUIRED if col not in first_chunk.columns
]

if missing_columns:
    raise SystemExit(
        "Missing required columns: " + ", ".join(missing_columns)
    )

print("Validating dataset...")

with tqdm(desc="Processed rows", unit=" rows") as bar:
    validate_chunk(first_chunk)
    bar.update(len(first_chunk))

    for chunk in reader:
        validate_chunk(chunk)
        bar.update(len(chunk))


# ================= QUALITY REPORT =================

with open(REPORT, "w", encoding="utf-8") as f:

    def section(title):
        f.write("\n" + "=" * 55 + "\n")
        f.write(title + "\n")
        f.write("=" * 55 + "\n")

    f.write("NEWS DATASET QUALITY ASSESSMENT REPORT\n")
    f.write(f"Total rows: {total_rows:,}\n")
    f.write(f"Sampled rows: {sampled_rows:,}\n")

    section("1. MISSING VALUES")
    for col, count in missing.items():
        f.write(f"{col}: {count:,}\n")

    section("2. DUPLICATE ANALYSIS")
    for col, count in duplicates.items():
        f.write(f"{col}: {count:,}\n")

    section("3. URL AND DATE VALIDATION")
    f.write(f"Invalid IDs: {invalid_ids:,}\n")
    f.write(f"Invalid URLs: {invalid_urls:,}\n")
    f.write(f"Invalid dates: {invalid_dates:,}\n")
    f.write(f"Future dates: {future_dates:,}\n")
    f.write(f"Dates before {MIN_YEAR}: {old_dates:,}\n")
    f.write(f"Publication year mismatches: {year_mismatches:,}\n")
    f.write(f"Earliest date: {min_date}\n")
    f.write(f"Latest date: {max_date}\n")

    section("4. WORD COUNT STATISTICS")
    if word_counts:
        words = np.array(word_counts)

        f.write(f"Minimum: {words.min():,}\n")
        f.write(f"Maximum: {words.max():,}\n")
        f.write(f"Average: {words.mean():.2f}\n")
        f.write(f"Median: {np.median(words):.2f}\n")
        f.write(f"25th percentile: {np.percentile(words, 25):.2f}\n")
        f.write(f"75th percentile: {np.percentile(words, 75):.2f}\n")

    section("5. PUBLICATION YEAR DISTRIBUTION")
    for year, count in sorted(year_counts.items()):
        f.write(f"{year}: {count:,}\n")

    section("6. DOMAIN ANALYSIS")
    f.write(f"Unique domains: {len(domain_counts):,}\n")
    f.write(f"Unknown authors: {unknown_authors:,}\n")

    f.write("\nTop 20 domains:\n")
    for domain, count in domain_counts.most_common(20):
        f.write(f"{domain}: {count:,}\n")

    f.write("\nLowest average word count (100+ articles):\n")
    averages = [
        (domain, domain_words[domain] / count)
        for domain, count in domain_counts.items()
        if count >= 100
    ]

    for domain, average in sorted(averages, key=lambda x: x[1])[:20]:
        f.write(f"{domain}: {average:.2f} words\n")

    section("7. SAMPLED TEXT QUALITY")
    for issue, count in issues.items():
        f.write(f"{issue}: {count:,}\n")

    section("8. OVERALL ASSESSMENT")

    duplicate_total = sum(duplicates.values())
    issue_total = sum(issues.values())

    critical_total = (
        sum(missing.values())
        + invalid_urls
        + invalid_dates
        + year_mismatches
    )

    if critical_total > 0:
        status = "FAIL"
    elif duplicate_total > 0 or issue_total > 0:
        status = "WARN"
    else:
        status = "PASS"

    f.write(f"Overall Status: {status}\n")
    f.write(f"Duplicate findings: {duplicate_total:,}\n")
    f.write(f"Sampled text issues: {issue_total:,}\n")

    f.write(
        "\nNote: This validation does not modify the source dataset.\n"
    )

print(f"\nValidation completed. Report saved to {REPORT}")
