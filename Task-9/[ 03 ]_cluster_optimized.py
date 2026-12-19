import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

INPUT_CSV = Path("cleaned_articles.csv")
INPUT_EMB = Path("embeddings.npy")
OUTPUT_CSV = Path("clustered_articles.csv")
OUTPUT_REPORT = Path("step3_clustering_report.md")

RANDOM_STATE = 42
K_CANDIDATES = [4, 5, 6, 7, 8, 9, 10]
MIN_CLUSTER_SHARE = 0.05
SILHOUETTE_SAMPLE = 10000


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def perpendicular_distances_2d(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    x0, y0 = float(xs[0]), float(ys[0])
    x1, y1 = float(xs[-1]), float(ys[-1])
    denom = float(np.hypot(x1 - x0, y1 - y0))
    if denom == 0.0:
        return np.zeros_like(xs, dtype=float)
    numer = np.abs((x1 - x0) * (y0 - ys) - (x0 - xs) * (y1 - y0))
    return numer / denom


def select_best_k(
    ks: list[int], inertias: list[float], silhouettes: list[float]
) -> tuple[int, int]:
    xs = np.asarray(ks, dtype=float)
    ys = np.asarray(inertias, dtype=float)
    dists = perpendicular_distances_2d(xs, ys)
    elbow_k = ks[int(np.argmax(dists))]

    e_norm = (dists - dists.min()) / (np.ptp(dists) + 1e-12)
    s_arr = np.asarray(silhouettes, dtype=float)
    s_norm = (s_arr - s_arr.min()) / (np.ptp(s_arr) + 1e-12)

    composite = 0.5 * e_norm + 0.5 * s_norm
    best_k = ks[int(np.argmax(composite))]
    return elbow_k, best_k


def extract_top_terms(
    texts: list[str], labels: np.ndarray, top_n: int = 8
) -> dict[int, list[str]]:
    vec = TfidfVectorizer(
        max_features=8000, stop_words="english", ngram_range=(1, 2), min_df=5
    )
    X = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    result: dict[int, list[str]] = {}
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        mean_tfidf = np.asarray(X[mask].mean(axis=0)).ravel()
        top_idx = mean_tfidf.argsort()[::-1][:top_n]
        result[int(cid)] = [str(t) for t in terms[top_idx]]
    return result


def main() -> None:
    set_seed(RANDOM_STATE)
    df = pd.read_csv(INPUT_CSV)
    embeddings = np.load(INPUT_EMB)

    if len(df) != len(embeddings):
        raise ValueError(
            f"Row mismatch: {INPUT_CSV} has {len(df)} rows, {INPUT_EMB} has {len(embeddings)} rows."
        )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = np.divide(embeddings, np.maximum(norms, 1e-12))

    text_col = "model_text" if "model_text" in df.columns else "summary"
    title_col = "clean_title" if "clean_title" in df.columns else "title"
    texts = df[text_col].astype(str).tolist()

    rng = np.random.default_rng(RANDOM_STATE)
    sil_size = min(SILHOUETTE_SAMPLE, len(embeddings))
    sil_idx = rng.choice(len(embeddings), size=sil_size, replace=False)

    inertias: list[float] = []
    silhouettes: list[float] = []
    models_by_k: dict[int, KMeans] = {}

    for k in K_CANDIDATES:
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=25,
            max_iter=400,
            tol=1e-4,
            random_state=RANDOM_STATE,
        )
        km.fit(embeddings)
        inertias.append(float(km.inertia_))
        sil = float(
            silhouette_score(embeddings[sil_idx], km.labels_[sil_idx], metric="cosine")
        )
        silhouettes.append(sil)
        models_by_k[k] = km

    elbow_k, best_k = select_best_k(K_CANDIDATES, inertias, silhouettes)
    best_km = models_by_k[best_k]
    raw_labels = best_km.labels_
    before_counts = pd.Series(raw_labels).value_counts().sort_index().to_dict()

    min_rows = max(1000, int(len(df) * MIN_CLUSTER_SHARE))
    centroids: dict[int, np.ndarray] = {}
    for cid in range(best_k):
        mask = raw_labels == cid
        c = embeddings[mask].mean(axis=0)
        c_norm = np.linalg.norm(c)
        centroids[cid] = c / c_norm if c_norm > 0 else c

    major_ids = [cid for cid, cnt in before_counts.items() if cnt >= min_rows]
    minor_ids = [cid for cid, cnt in before_counts.items() if cnt < min_rows]

    if len(major_ids) < 2:
        ranked = sorted(before_counts, key=before_counts.get, reverse=True)
        major_ids = ranked[: max(2, min(4, len(ranked)))]
        minor_ids = [cid for cid in ranked if cid not in major_ids]

    merge_map = {cid: cid for cid in major_ids}
    merge_notes: list[str] = []
    for mid in minor_ids:
        sims = {
            maj: float(cosine_similarity([centroids[mid]], [centroids[maj]])[0][0])
            for maj in major_ids
        }
        best_maj = max(sims, key=sims.get)
        merge_map[mid] = best_maj
        merge_notes.append(
            f"- Raw Cluster `{mid}` ({before_counts[mid]:,} rows) -> merged into Cluster `{best_maj}` "
            f"(cosine similarity: `{sims[best_maj]:.4f}`)"
        )

    merged_labels = np.array([merge_map[int(lbl)] for lbl in raw_labels])
    unique_ids = sorted(set(merged_labels))
    remap = {old_id: new_id for new_id, old_id in enumerate(unique_ids)}

    df["cluster_id"] = [remap[int(lbl)] for lbl in merged_labels]
    df["category"] = [f"Cluster_{cid}" for cid in df["cluster_id"]]
    df.to_csv(OUTPUT_CSV, index=False)

    after_counts = df["cluster_id"].value_counts().sort_index().to_dict()
    kw_map = extract_top_terms(texts, df["cluster_id"].to_numpy(), top_n=8)

    k_scan_rows = []
    for i, (k, ine, sil) in enumerate(zip(K_CANDIDATES, inertias, silhouettes)):
        drop_pct = (
            f"{(inertias[i - 1] - ine) / inertias[i - 1] * 100:.2f}%"
            if i > 0
            else "—"
        )
        markers = []
        if k == elbow_k:
            markers.append("Elbow")
        if k == best_k:
            markers.append("Selected")
        tag = f" (`{' / '.join(markers)}`)" if markers else ""
        k_scan_rows.append(f"| {k}{tag} | {ine:,.2f} | {drop_pct} | {sil:.4f} |")

    before_rows = "\n".join(
        [
            f"| Raw Cluster {k} | {v:,} | {v / len(df) * 100:.1f}% |"
            for k, v in before_counts.items()
        ]
    )
    after_rows = "\n".join(
        [
            f"| Cluster {k} | {v:,} | {v / len(df) * 100:.1f}% |"
            for k, v in after_counts.items()
        ]
    )
    merges_md = (
        "\n".join(merge_notes)
        if merge_notes
        else "- All clusters exceeded the minimum share threshold; 0 merges needed."
    )

    inspection_md = []
    for cid in sorted(after_counts.keys()):
        sub = df[df["cluster_id"] == cid]
        terms_str = ", ".join(kw_map.get(int(cid), []))
        titles_str = "\n".join(
            [f"  - {t}" for t in sub[title_col].astype(str).head(5).tolist()]
        )
        inspection_md.append(
            f"### Cluster {cid} ({len(sub):,} rows | {len(sub) / len(df) * 100:.1f}%)\n"
            f"- **Top TF-IDF Terms:** {terms_str}\n"
            f"- **Sample Headlines:**\n{titles_str}"
        )

    report = f"""# Step 3 Report: Optimized KMeans Clustering & Balance Guardrail

## Configuration
- **Input CSV:** `{INPUT_CSV}` ({len(df):,} rows)
- **Input Embeddings:** `{INPUT_EMB}` (`shape={embeddings.shape}`)
- **Algorithm:** `KMeans` (`init="k-means++"`, `n_init=25`, `max_iter=400`, `random_state={RANDOM_STATE}`)
- **Elbow `k`:** `{elbow_k}` | **Selected Optimal `k`:** `{best_k}`
- **Minimum Cluster Threshold:** `{min_rows:,}` rows (`{MIN_CLUSTER_SHARE * 100:.0f}%` of dataset)

## Model Selection Scan (`k = {K_CANDIDATES[0]}..{K_CANDIDATES[-1]}`)
| `k` | Inertia (WCSS) | % Inertia Drop | Cosine Silhouette ({sil_size:,} sample) |
| :---: | :---: | :---: | :---: |
{chr(10).join(k_scan_rows)}

## Before Merging (Raw Clusters at `k={best_k}`)
| Raw Cluster | Articles | Share |
| :--- | :---: | :---: |
{before_rows}

## Imbalance Guardrail (Centroid Cosine Merges)
{merges_md}

## After Merging (Final Balanced Clusters)
| Cluster ID | Articles | Share |
| :--- | :---: | :---: |
{after_rows}

## Cluster Inspection (For Final Category Labeling)
{chr(10).join(inspection_md)}
"""
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(
        f"Done. Elbow k={elbow_k}, Selected k={best_k}, Final clusters={len(after_counts)}."
    )
    print(f"Saved {OUTPUT_CSV} and {OUTPUT_REPORT}.")


if __name__ == "__main__":
    main()