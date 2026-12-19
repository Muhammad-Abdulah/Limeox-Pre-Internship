from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

INPUT_CSV = Path("clustered_articles.csv")
INPUT_EMB = Path("embeddings.npy")
OUTPUT_CSV = Path("labeled_articles.csv")
OUTPUT_REPORT = Path("step4_labeling_report.md")

RANDOM_STATE = 42
SAMPLES_PER_CLUSTER = 15

CATEGORY_MAP: dict[int, str] = {
    0: "Science & Space",
    1: "Sports",
    2: "Politics & Elections",
    3: "Entertainment & Culture",
    4: "Business & Markets",
    5: "Health & Wellness",
    6: "World & Crime News",
    7: "AI & Technology",
    8: "Deals & Shopping",
}


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    embeddings = np.load(INPUT_EMB)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = np.divide(embeddings, np.maximum(norms, 1e-12))

    df["cluster_id"] = df["cluster_id"].astype(int)
    unknown_ids = sorted(set(df["cluster_id"]) - set(CATEGORY_MAP.keys()))
    if unknown_ids:
        raise ValueError(f"Unmapped cluster_id values found: {unknown_ids}")

    # Compute normalized centroids for each final cluster
    cluster_ids = sorted(CATEGORY_MAP.keys())
    centroids = np.vstack(
        [
            embeddings[df["cluster_id"].to_numpy() == cid].mean(axis=0)
            for cid in cluster_ids
        ]
    )
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = np.divide(centroids, np.maximum(c_norms, 1e-12))

    # Cosine similarity of every article to every cluster centroid
    sims = cosine_similarity(embeddings, centroids)
    assigned_sim = sims[np.arange(len(df)), df["cluster_id"].to_numpy()]

    sims_masked = sims.copy()
    sims_masked[np.arange(len(df)), df["cluster_id"].to_numpy()] = -1.0
    second_best_sim = sims_masked.max(axis=1)
    margin = assigned_sim - second_best_sim

    df["centroid_sim"] = np.round(assigned_sim, 4)
    df["confidence_margin"] = np.round(margin, 4)

    label_names = sorted(set(CATEGORY_MAP.values()))
    name_to_id = {name: idx for idx, name in enumerate(label_names)}

    df["category"] = df["cluster_id"].map(CATEGORY_MAP)
    df["label_id"] = df["category"].map(name_to_id).astype(int)
    df.to_csv(OUTPUT_CSV, index=False)

    title_col = "clean_title" if "clean_title" in df.columns else "title"

    summary_rows = []
    audit_blocks = []
    for cid in cluster_ids:
        cat = CATEGORY_MAP[cid]
        lid = name_to_id[cat]
        sub = df[df["cluster_id"] == cid]
        high_conf_pct = (sub["confidence_margin"] >= 0.02).mean() * 100
        mean_sim = sub["centroid_sim"].mean()

        summary_rows.append(
            f"| {lid} | `{cat}` | {len(sub):,} | {len(sub) / len(df) * 100:.2f}% | "
            f"{mean_sim:.4f} | {high_conf_pct:.1f}% |"
        )

        sample_titles = (
            sub[title_col]
            .astype(str)
            .sample(n=min(SAMPLES_PER_CLUSTER, len(sub)), random_state=RANDOM_STATE)
            .tolist()
        )
        bullets = "\n".join([f"  - {t}" for t in sample_titles])
        audit_blocks.append(
            f"### `{cat}` (Cluster {cid} -> Label {lid} | {len(sub):,} rows | High-Margin: {high_conf_pct:.1f}%)\n"
            f"{bullets}"
        )

    report = f"""# Step 4 Report: Category Mapping & Label Quality Audit

## Overview
- **Input CSV:** `{INPUT_CSV}` ({len(df):,} rows)
- **Output CSV:** `{OUTPUT_CSV}` (includes `category`, `label_id`, `centroid_sim`, `confidence_margin`)
- **Total Classes:** `{len(label_names)}`
- **Overall High-Margin Share (`margin >= 0.02`):** `{(df['confidence_margin'] >= 0.02).mean() * 100:.1f}%`

## Class Distribution & Centroid Confidence
| Label ID | Category | Articles | Share (%) | Mean Centroid Sim | High-Margin Share (`>=0.02`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
{chr(10).join(summary_rows)}

## Random Sample Audit ({SAMPLES_PER_CLUSTER} Headlines per Category)
{chr(10).join(audit_blocks)}
"""
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(f"Saved {OUTPUT_CSV} and {OUTPUT_REPORT}.")


if __name__ == "__main__":
    main()