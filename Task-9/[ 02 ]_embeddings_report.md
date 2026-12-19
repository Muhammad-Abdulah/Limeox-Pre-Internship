# Step 2 Report: Dense Embeddings (Feature Engineering)

| Metric / Setting | Value |
| :--- | :--- |
| Input File | `cleaned_articles.csv` |
| Rows Embedded | 47,217 |
| Embedding Model | `BAAI/bge-small-en-v1.5` |
| Precision | `float16` inference -> `float32` saved array |
| Hardware | `NVIDIA GeForce RTX 3060 Laptop GPU` (`batch_size=256`, `max_seq_length=256`) |
| Random State | `42` |
| Output Shape | `(47217, 384)` |
| Elapsed Time | `54.6s` |
| Saved File | `embeddings.npy` |
