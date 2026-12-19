# Step 5 Report: Supervised Encoder Evaluation

## Setup & Hyperparameters
- **Input CSV:** `labeled_articles.csv`
- **Usable Rows After Filtering:** `47,217` (`DROP_SHORT_STUBS=True`)
- **Split Sizes (Stratified 80/10/10):** Train `37,773` | Val `4,722` | Test `4,722`
- **Hardware & Precision:** `NVIDIA GeForce RTX 3060 Laptop GPU` (`bf16=False`, `fp16=True`)
- **Model & Schedule:** `distilbert-base-uncased` (`max_len=192`, `batch_size=16`, `grad_accum=2`, `epochs=3`, `lr=3e-05`, `cosine` + `warmup_steps=354`, `label_smoothing=0.0`)
- **Saved Artifacts:** `best_news_classifier/` (`model`, `tokenizer`, `metrics.json`)

## Loss & Validation Progression
| Epoch / Step | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 |
| :---: | :---: | :---: | :---: | :---: |
| 0.08 | 4.216 | - | - | - |
| 0.17 | 2.4785 | - | - | - |
| 0.25 | 1.2443 | - | - | - |
| 0.34 | 0.9598 | - | - | - |
| 0.42 | 0.8451 | - | - | - |
| 0.51 | 0.7782 | - | - | - |
| 0.59 | 0.7715 | - | - | - |
| 0.68 | 0.737 | - | - | - |
| 0.76 | 0.718 | - | - | - |
| 0.85 | 0.6647 | - | - | - |
| 0.93 | 0.6047 | - | - | - |
| 1.0 | - | 0.3085 | 0.8909 | 0.8929 |
| 1.02 | 0.6213 | - | - | - |
| 1.1 | 0.3794 | - | - | - |
| 1.19 | 0.4061 | - | - | - |
| 1.27 | 0.4147 | - | - | - |
| 1.35 | 0.4143 | - | - | - |
| 1.44 | 0.4071 | - | - | - |
| 1.52 | 0.3507 | - | - | - |
| 1.61 | 0.374 | - | - | - |
| 1.69 | 0.3606 | - | - | - |
| 1.78 | 0.3589 | - | - | - |
| 1.86 | 0.3523 | - | - | - |
| 1.95 | 0.3633 | - | - | - |
| 2.0 | - | 0.3061 | 0.8956 | 0.8972 |
| 2.03 | 0.2987 | - | - | - |
| 2.12 | 0.1679 | - | - | - |
| 2.2 | 0.1475 | - | - | - |
| 2.29 | 0.1375 | - | - | - |
| 2.37 | 0.1616 | - | - | - |
| 2.46 | 0.1615 | - | - | - |
| 2.54 | 0.1531 | - | - | - |
| 2.63 | 0.1242 | - | - | - |
| 2.71 | 0.1664 | - | - | - |
| 2.79 | 0.1672 | - | - | - |
| 2.88 | 0.1411 | - | - | - |
| 2.96 | 0.1305 | - | - | - |
| 3.0 | - | 0.3259 | 0.9043 | 0.906 |

## Held-Out Test Summary
- **Final Train Loss:** `0.5879`
- **Best Val Loss:** `0.3259`
- **Test Accuracy:** `0.9026` (`90.26%`)
- **Test Macro-F1:** `0.9043`
- **Test Weighted-F1:** `0.9026`

## Per-Cluster / Per-Category Metrics (Test Set)
| Label ID | Category | Precision | Recall | F1-Score | Support |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | `AI & Technology` | 0.8987 | 0.8883 | 0.8935 | 609 |
| 1 | `Business & Markets` | 0.8525 | 0.8491 | 0.8508 | 497 |
| 2 | `Deals & Shopping` | 0.9013 | 0.9272 | 0.9141 | 522 |
| 3 | `Entertainment & Culture` | 0.8884 | 0.8963 | 0.8923 | 675 |
| 4 | `Health & Wellness` | 0.9530 | 0.9320 | 0.9424 | 544 |
| 5 | `Politics & Elections` | 0.9299 | 0.8853 | 0.9070 | 584 |
| 6 | `Science & Space` | 0.9109 | 0.8902 | 0.9004 | 264 |
| 7 | `Sports` | 0.9504 | 0.9710 | 0.9606 | 414 |
| 8 | `World & Crime News` | 0.8605 | 0.8956 | 0.8777 | 613 |

## Confusion Matrix (Rows = True, Columns = Predicted)
| True \ Pred | AI & Technology | Business & Markets | Deals & Shopping | Entertainment & Culture | Health & Wellness | Politics & Elections | Science & Space | Sports | World & Crime News |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AI & Technology** | 541 (88.8%) | 25 (4.1%) | 18 (3.0%) | 9 (1.5%) | 3 (0.5%) | 3 (0.5%) | 3 (0.5%) | 1 (0.2%) | 6 (1.0%) |
| **Business & Markets** | 26 (5.2%) | 422 (84.9%) | 11 (2.2%) | 6 (1.2%) | 2 (0.4%) | 12 (2.4%) | 1 (0.2%) | 2 (0.4%) | 15 (3.0%) |
| **Deals & Shopping** | 12 (2.3%) | 4 (0.8%) | 484 (92.7%) | 10 (1.9%) | 7 (1.3%) | 0 (0.0%) | 2 (0.4%) | 1 (0.2%) | 2 (0.4%) |
| **Entertainment & Culture** | 8 (1.2%) | 9 (1.3%) | 5 (0.7%) | 605 (89.6%) | 7 (1.0%) | 4 (0.6%) | 6 (0.9%) | 14 (2.1%) | 17 (2.5%) |
| **Health & Wellness** | 4 (0.7%) | 1 (0.2%) | 13 (2.4%) | 7 (1.3%) | 507 (93.2%) | 0 (0.0%) | 6 (1.1%) | 0 (0.0%) | 6 (1.1%) |
| **Politics & Elections** | 7 (1.2%) | 16 (2.7%) | 0 (0.0%) | 14 (2.4%) | 1 (0.2%) | 517 (88.5%) | 0 (0.0%) | 0 (0.0%) | 29 (5.0%) |
| **Science & Space** | 2 (0.8%) | 2 (0.8%) | 0 (0.0%) | 10 (3.8%) | 2 (0.8%) | 1 (0.4%) | 235 (89.0%) | 0 (0.0%) | 12 (4.5%) |
| **Sports** | 0 (0.0%) | 1 (0.2%) | 1 (0.2%) | 7 (1.7%) | 0 (0.0%) | 1 (0.2%) | 0 (0.0%) | 402 (97.1%) | 2 (0.5%) |
| **World & Crime News** | 2 (0.3%) | 15 (2.4%) | 5 (0.8%) | 13 (2.1%) | 3 (0.5%) | 18 (2.9%) | 5 (0.8%) | 3 (0.5%) | 549 (89.6%) |

## Full Scikit-Learn Classification Report
```text
                            precision    recall  f1-score   support

        AI & Technology     0.8987    0.8883    0.8935       609
     Business & Markets     0.8525    0.8491    0.8508       497
       Deals & Shopping     0.9013    0.9272    0.9141       522
Entertainment & Culture     0.8884    0.8963    0.8923       675
      Health & Wellness     0.9530    0.9320    0.9424       544
   Politics & Elections     0.9299    0.8853    0.9070       584
        Science & Space     0.9109    0.8902    0.9004       264
                 Sports     0.9504    0.9710    0.9606       414
     World & Crime News     0.8605    0.8956    0.8777       613

               accuracy                         0.9026      4722
              macro avg     0.9051    0.9039    0.9043      4722
           weighted avg     0.9030    0.9026    0.9026      4722
```
