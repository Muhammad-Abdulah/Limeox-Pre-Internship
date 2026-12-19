from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("best_news_classifier")
MAX_LEN = 192

app = FastAPI(title="News Classifier API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_DIR.exists():
    raise RuntimeError(f"Model directory not found: {MODEL_DIR.resolve()}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()
if device.type == "cuda":
    model.half()


class PredictRequest(BaseModel):
    text: str
    top_k: int = 3


class PredictionItem(BaseModel):
    rank: int
    label_id: int
    category: str
    confidence: float
    confidence_pct: str


class PredictResponse(BaseModel):
    predictions: List[PredictionItem]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": str(device), "num_labels": model.config.num_labels}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    cleaned = " ".join(req.text.strip().split())
    if not cleaned:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    k = max(1, min(req.top_k, model.config.num_labels))
    encoded = tokenizer(
        cleaned,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    inputs = {key: val.to(device) for key, val in encoded.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits.float(), dim=-1)[0]
        top_probs, top_indices = torch.topk(probs, k=k)

    results: List[PredictionItem] = []
    for idx, (prob, label_idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), start=1):
        cid = int(label_idx)
        category_name = model.config.id2label.get(cid, str(cid))
        results.append(
            PredictionItem(
                rank=idx,
                label_id=cid,
                category=category_name,
                confidence=round(prob, 6),
                confidence_pct=f"{prob * 100:.1f}%",
            )
        )

    return PredictResponse(predictions=results)