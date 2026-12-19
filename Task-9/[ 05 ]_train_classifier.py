import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

INPUT_CSV = Path("labeled_articles.csv")
OUTPUT_DIR = Path("best_news_classifier")
OUTPUT_REPORT = Path("step5_eval_report.md")

RANDOM_STATE = 42
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 192
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
EPOCHS = 3
LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.0
MAX_GRAD_NORM = 1.0
DROP_SHORT_STUBS = True


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class StopOnCollapseCallback(TrainerCallback):
    """Stops early after Epoch 1 if validation loss is non-finite or predictions collapse to 1 class."""

    def __init__(self, eval_dataset, id2label: dict[int, str]):
        self.eval_dataset = eval_dataset
        self.id2label = id2label
        self.trainer = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.trainer is None or state.epoch is None:
            return
        if round(float(state.epoch)) == 1:
            pred_out = self.trainer.predict(self.eval_dataset)
            clean_logits = np.nan_to_num(
                pred_out.predictions, nan=0.0, posinf=0.0, neginf=0.0
            )
            preds = np.argmax(clean_logits, axis=-1)
            unique_preds, counts = np.unique(preds, return_counts=True)
            summary = ", ".join(
                [f"{uid} ({self.id2label.get(int(uid), uid)}): {c}" for uid, c in zip(unique_preds, counts)]
            )
            val_loss = metrics.get("eval_loss") if metrics else None
            print(
                f"\n[Epoch 1 Check] val_loss={val_loss} | "
                f"Unique predicted classes ({len(unique_preds)}): {summary}"
            )
            if len(unique_preds) <= 1 or (val_loss is not None and not np.isfinite(val_loss)):
                print("[STOPPING EARLY] Collapse or NaN detected at Epoch 1.")
                control.should_training_stop = True


def build_input_text(df: pd.DataFrame) -> pd.Series:
    if "model_text" in df.columns:
        return df["model_text"].fillna("").astype(str)
    title_col = "clean_title" if "clean_title" in df.columns else "title"
    titles = (
        df[title_col].fillna("").astype(str)
        if title_col in df.columns
        else pd.Series([""] * len(df))
    )
    if "summary" in df.columns:
        summaries = df["summary"].fillna("").astype(str)
        return (titles + " - " + summaries).str.strip(" -")
    return titles


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    clean_logits = np.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
    preds = np.argmax(clean_logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def format_confusion_matrix_md(cm: np.ndarray, class_names: list[str]) -> str:
    header = "| True \\ Pred | " + " | ".join(class_names) + " |"
    align = "|:---:|" + "|".join([":---:" for _ in class_names]) + "|"
    rows = []
    for i, cname in enumerate(class_names):
        row_total = cm[i].sum()
        cells = []
        for j in range(len(class_names)):
            pct = (cm[i, j] / row_total * 100) if row_total > 0 else 0.0
            cells.append(f"{cm[i, j]} ({pct:.1f}%)")
        rows.append(f"| **{cname}** | " + " | ".join(cells) + " |")
    return "\n".join([header, align, *rows])


def main() -> None:
    print("=== FINAL RUN: DISTILBERT-BASE-UNCASED (FP16, LR=3e-5, 3 EPOCHS) ===")
    set_seed(RANDOM_STATE)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. RTX 3060 is required for fast fine-tuning.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = False
    use_fp16 = True
    print(f"Using GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={use_bf16}, fp16={use_fp16}")

    df = pd.read_csv(INPUT_CSV)
    df = df.dropna(subset=["label_id", "category"]).copy()
    df["label_id"] = df["label_id"].astype(int)
    df["text"] = build_input_text(df).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0].copy()

    if DROP_SHORT_STUBS:
        word_counts = df["text"].str.split().str.len()
        df = df[word_counts >= 4].copy()

    label_cols = df[["label_id", "category"]].drop_duplicates().sort_values("label_id")
    num_labels = int(df["label_id"].nunique())
    id2label = {int(r.label_id): str(r.category) for r in label_cols.itertuples()}
    label2id = {v: k for k, v in id2label.items()}
    ordered_ids = sorted(id2label.keys())
    if ordered_ids != list(range(num_labels)):
        raise ValueError(f"Non-contiguous label_ids found: {ordered_ids}")
    target_names = [id2label[i] for i in ordered_ids]

    print(f"Loaded {len(df):,} rows across {num_labels} classes: {id2label}")

    texts = df["text"].tolist()
    labels = df["label_id"].tolist()

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=0.50,
        stratify=temp_labels,
        random_state=RANDOM_STATE,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = NewsDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_ds = NewsDataset(val_texts, val_labels, tokenizer, MAX_LEN)
    test_ds = NewsDataset(test_texts, test_labels, tokenizer, MAX_LEN)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    ).cuda()
    print(f"Model device: {next(model.parameters()).device}")

    effective_batch = max(1, BATCH_SIZE * GRAD_ACCUM_STEPS)
    steps_per_epoch = max(1, (len(train_ds) + effective_batch - 1) // effective_batch)
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        eval_accumulation_steps=16,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=WEIGHT_DECAY,
        label_smoothing_factor=LABEL_SMOOTHING,
        max_grad_norm=MAX_GRAD_NORM,
        bf16=use_bf16,
        fp16=use_fp16,
        seed=RANDOM_STATE,
        logging_steps=100,
        save_total_limit=1,
        report_to="none",
    )

    stop_cb = StopOnCollapseCallback(val_ds, id2label)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[stop_cb],
    )
    stop_cb.trainer = trainer

    train_result = trainer.train()
    val_eval = trainer.evaluate()

    test_pred_out = trainer.predict(test_ds)
    test_logits = np.nan_to_num(
        test_pred_out.predictions, nan=0.0, posinf=0.0, neginf=0.0
    )
    test_preds = np.argmax(test_logits, axis=-1)

    test_acc = float(accuracy_score(test_labels, test_preds))
    test_macro_f1 = float(f1_score(test_labels, test_preds, average="macro"))
    test_weighted_f1 = float(f1_score(test_labels, test_preds, average="weighted"))

    prec, rec, f1, sup = precision_recall_fscore_support(
        test_labels,
        test_preds,
        labels=ordered_ids,
        zero_division=0,
    )

    per_class_rows = []
    per_class_records = []
    for idx, cid in enumerate(ordered_ids):
        cname = id2label[cid]
        p_val = float(prec[idx])
        r_val = float(rec[idx])
        f_val = float(f1[idx])
        s_val = int(sup[idx])
        per_class_rows.append(
            f"| {cid} | `{cname}` | {p_val:.4f} | {r_val:.4f} | {f_val:.4f} | {s_val:,} |"
        )
        per_class_records.append(
            {
                "label_id": cid,
                "category": cname,
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "f1": round(f_val, 4),
                "support": s_val,
            }
        )

    cm = confusion_matrix(test_labels, test_preds, labels=ordered_ids)
    cm_md = format_confusion_matrix_md(cm, target_names)
    cls_report = classification_report(
        test_labels,
        test_preds,
        labels=ordered_ids,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    epoch_logs = {}
    for entry in trainer.state.log_history:
        ep = entry.get("epoch")
        if ep is None:
            continue
        ep_key = round(float(ep), 2)
        epoch_logs.setdefault(ep_key, {})
        if "loss" in entry:
            epoch_logs[ep_key]["train_loss"] = round(float(entry["loss"]), 4)
        if "eval_loss" in entry:
            val_l = float(entry["eval_loss"])
            epoch_logs[ep_key]["val_loss"] = round(val_l, 4) if np.isfinite(val_l) else "nan"
        if "eval_macro_f1" in entry:
            epoch_logs[ep_key]["val_macro_f1"] = round(float(entry["eval_macro_f1"]), 4)
        if "eval_accuracy" in entry:
            epoch_logs[ep_key]["val_accuracy"] = round(float(entry["eval_accuracy"]), 4)

    loss_rows = "\n".join(
        [
            f"| {ep} | {vals.get('train_loss', '-')} | {vals.get('val_loss', '-')} | "
            f"{vals.get('val_accuracy', '-')} | {vals.get('val_macro_f1', '-')} |"
            for ep, vals in sorted(epoch_logs.items())
            if "val_loss" in vals or "train_loss" in vals
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    val_loss_num = float(val_eval.get("eval_loss", 0.0))
    val_acc_num = float(val_eval.get("eval_accuracy", 0.0))
    val_f1_num = float(val_eval.get("eval_macro_f1", 0.0))

    metrics_json = {
        "model": MODEL_NAME,
        "gpu": gpu_name,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": warmup_steps,
        "label_smoothing": LABEL_SMOOTHING,
        "train_loss": round(float(train_result.training_loss), 4)
        if np.isfinite(train_result.training_loss)
        else "nan",
        "val_loss": round(val_loss_num, 4) if np.isfinite(val_loss_num) else "nan",
        "val_accuracy": round(val_acc_num, 4),
        "val_macro_f1": round(val_f1_num, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "test_weighted_f1": round(test_weighted_f1, 4),
        "per_class": per_class_records,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    val_loss_str = f"{val_loss_num:.4f}" if np.isfinite(val_loss_num) else "nan"
    train_loss_str = (
        f"{train_result.training_loss:.4f}"
        if np.isfinite(train_result.training_loss)
        else "nan"
    )

    report_lines = [
        "# Step 5 Report: Supervised Encoder Evaluation",
        "",
        "## Setup & Hyperparameters",
        f"- **Input CSV:** `{INPUT_CSV}`",
        f"- **Usable Rows After Filtering:** `{len(df):,}` (`DROP_SHORT_STUBS={DROP_SHORT_STUBS}`)",
        f"- **Split Sizes (Stratified 80/10/10):** Train `{len(train_texts):,}` | Val `{len(val_texts):,}` | Test `{len(test_texts):,}`",
        f"- **Hardware & Precision:** `{gpu_name}` (`bf16={use_bf16}`, `fp16={use_fp16}`)",
        f"- **Model & Schedule:** `{MODEL_NAME}` (`max_len={MAX_LEN}`, `batch_size={BATCH_SIZE}`, `grad_accum={GRAD_ACCUM_STEPS}`, `epochs={EPOCHS}`, `lr={LEARNING_RATE}`, `cosine` + `warmup_steps={warmup_steps}`, `label_smoothing={LABEL_SMOOTHING}`)",
        f"- **Saved Artifacts:** `{OUTPUT_DIR}/` (`model`, `tokenizer`, `metrics.json`)",
        "",
        "## Loss & Validation Progression",
        "| Epoch / Step | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 |",
        "| :---: | :---: | :---: | :---: | :---: |",
        loss_rows,
        "",
        "## Held-Out Test Summary",
        f"- **Final Train Loss:** `{train_loss_str}`",
        f"- **Best Val Loss:** `{val_loss_str}`",
        f"- **Test Accuracy:** `{test_acc:.4f}` (`{test_acc * 100:.2f}%`)",
        f"- **Test Macro-F1:** `{test_macro_f1:.4f}`",
        f"- **Test Weighted-F1:** `{test_weighted_f1:.4f}`",
        "",
        "## Per-Cluster / Per-Category Metrics (Test Set)",
        "| Label ID | Category | Precision | Recall | F1-Score | Support |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
        "\n".join(per_class_rows),
        "",
        "## Confusion Matrix (Rows = True, Columns = Predicted)",
        cm_md,
        "",
        "## Full Scikit-Learn Classification Report",
        "```text",
        cls_report.strip(),
        "```",
    ]
    report = "\n".join(report_lines) + "\n"
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(
        f"Done. TrainLoss={train_loss_str} | "
        f"ValLoss={val_loss_str} | "
        f"TestAcc={test_acc:.4f} | TestMacroF1={test_macro_f1:.4f}"
    )
    print(f"Saved model + metrics to {OUTPUT_DIR} and report to {OUTPUT_REPORT}.")


if __name__ == "__main__":
    main()