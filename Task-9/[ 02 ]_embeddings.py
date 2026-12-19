import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

INPUT_CSV = Path("cleaned_articles.csv")
OUTPUT_EMB = Path("embeddings.npy")
OUTPUT_REPORT = Path("step2_embeddings_report.md")

RANDOM_STATE = 42
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 256  # Fast on RTX 3060 (6GB VRAM) with fp16; drop to 128 if needed


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    t0 = time.perf_counter()
    set_seed(RANDOM_STATE)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Check your PyTorch + RTX 3060 setup.")

    gpu_name = torch.cuda.get_device_name(0)
    df = pd.read_csv(INPUT_CSV)
    text_col = "model_text" if "model_text" in df.columns else "summary"
    texts = df[text_col].astype(str).tolist()

    model = SentenceTransformer(EMBED_MODEL, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 256

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.save(OUTPUT_EMB, embeddings)
    elapsed = time.perf_counter() - t0

    report = f"""# Step 2 Report: Dense Embeddings (Feature Engineering)

| Metric / Setting | Value |
| :--- | :--- |
| Input File | `{INPUT_CSV}` |
| Rows Embedded | {len(texts):,} |
| Embedding Model | `{EMBED_MODEL}` |
| Precision | `float16` inference -> `float32` saved array |
| Hardware | `{gpu_name}` (`batch_size={BATCH_SIZE}`, `max_seq_length=256`) |
| Random State | `{RANDOM_STATE}` |
| Output Shape | `{embeddings.shape}` |
| Elapsed Time | `{elapsed:.1f}s` |
| Saved File | `{OUTPUT_EMB}` |
"""
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(f"Done in {elapsed:.1f}s on {gpu_name}. Saved {OUTPUT_EMB} {embeddings.shape} and {OUTPUT_REPORT}.")


if __name__ == "__main__":
    main()