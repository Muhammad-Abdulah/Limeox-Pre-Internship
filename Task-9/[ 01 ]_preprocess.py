from pathlib import Path
import pandas as pd

INPUT_CSV = Path("Data.csv")
OUTPUT_CSV = Path("cleaned_articles.csv")
OUTPUT_REPORT = Path("step1_cleaning_report.md")


def main():
    df = pd.read_csv(INPUT_CSV)
    before_total = len(df)

    missing_title = int(df["title"].isna().sum())
    missing_summary = int(df["summary"].isna().sum())
    dup_urls = int(df["url"].duplicated().sum()) if "url" in df.columns else 0
    dup_titles = int(df["title"].duplicated().sum())

    # 1. Remove only missing/blank titles or summaries
    df = df[df["title"].notna() & df["summary"].notna()].copy()
    df["clean_title"] = df["title"].astype(str).str.strip()
    df["clean_summary"] = df["summary"].astype(str).str.strip()
    df = df[(df["clean_title"] != "") & (df["clean_summary"] != "")].copy()

    # 2. Remove exact duplicates (prevents train/test leakage)
    if "url" in df.columns:
        df = df.drop_duplicates(subset=["url"], keep="first")
    df = df.drop_duplicates(subset=["clean_title"], keep="first")

    # 3. Combine into unified model_text
    df["model_text"] = "Title: " + df["clean_title"] + "\nSummary: " + df["clean_summary"]
    df = df.reset_index(drop=True)

    after_total = len(df)
    removed = before_total - after_total

    df.to_csv(OUTPUT_CSV, index=False)

    report = f"""# Step 1 Report: Verification & Deduplication

| Metric | Before | After |
| :--- | :---: | :---: |
| Total Articles | {before_total:,} | {after_total:,} |
| Removed Rows | — | {removed:,} |
| Missing Titles | {missing_title:,} | 0 |
| Missing Summaries | {missing_summary:,} | 0 |
| Duplicate URLs | {dup_urls:,} | 0 |
| Duplicate Titles | {dup_titles:,} | 0 |
"""
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(f"Done: {after_total:,} rows kept ({removed:,} duplicates/empty rows removed).")


if __name__ == "__main__":
    main()
    