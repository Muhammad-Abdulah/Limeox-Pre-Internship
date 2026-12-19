import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from step5_train_classifier import (
    INPUT_CSV, OUTPUT_DIR, RANDOM_STATE, MAX_LEN, build_input_text
)

df = pd.read_csv(INPUT_CSV).dropna(subset=["label_id", "category"]).copy()
df["label_id"] = df["label_id"].astype(int)
df["text"] = build_input_text(df).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df["text"].str.len() > 0]
df = df[df["text"].str.split().str.len() >= 4]

texts, labels = df["text"].tolist(), df["label_id"].tolist()
_, t_texts, _, t_labels = train_test_split(
    texts, labels, test_size=0.20, stratify=labels, random_state=RANDOM_STATE)
_, test_texts, _, test_labels = train_test_split(
    t_texts, t_labels, test_size=0.50, stratify=t_labels, random_state=RANDOM_STATE)

tok = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).cuda().eval()
id2label = model.config.id2label

rows = []
for i in range(0, len(test_texts), 32):
    batch = test_texts[i:i + 32]
    enc = tok(batch, truncation=True, padding=True, max_length=MAX_LEN,
              return_tensors="pt").to("cuda")
    with torch.inference_mode():
        probs = F.softmax(model(**enc).logits.float(), dim=-1).cpu()
    top2 = torch.topk(probs, 2)
    for j, txt in enumerate(batch):
        p1, p2 = top2.indices[j].tolist()
        rows.append({
            "text": txt,
            "true": id2label[test_labels[i + j]],
            "pred": id2label[p1],
            "conf": round(top2.values[j][0].item(), 4),
            "second": id2label[p2],
            "second_conf": round(top2.values[j][1].item(), 4),
        })

res = pd.DataFrame(rows)
errors = res[res.true != res.pred].sort_values("conf", ascending=False)
errors.to_csv("test_errors.csv", index=False)

print(f"Errors: {len(errors)} / {len(res)}")
print(f"Wrong with conf > 95%: {(errors.conf > 0.95).sum()}")
print(f"Mean conf when correct: {res[res.true == res.pred].conf.mean():.3f}")
print(f"Mean conf when wrong:   {errors.conf.mean():.3f}")
print("\nTop confused pairs:")
print(errors.groupby(["true", "pred"]).size().sort_values(ascending=False).head(10))
print("\nMost confident WRONG examples:")
for r in errors.head(15).itertuples():
    print(f"[{r.conf:.2f}] true={r.true} | pred={r.pred}\n   {r.text[:160]}\n")