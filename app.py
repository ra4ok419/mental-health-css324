"""Web demo: type how you feel -> predicted mental-health category.

Run from the repo root:  .venv/Scripts/uvicorn app:app --port 8000   then open http://localhost:8000
Model: models/roberta_headtail + Suicidal threshold from outputs/thresholds.json (see notebooks 04, 05, 08).
"""
import json
import re

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.common import LABELS, OUT, ROOT, normalize, predict_with_threshold
from src.train import encode

MODEL_NAME = "roberta_headtail"
TRUNC = "headtail"
THRESHOLD = json.load(open(OUT / "thresholds.json"))[MODEL_NAME]["suicidal_threshold"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(ROOT / "models" / MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(ROOT / "models" / MODEL_NAME).to(DEVICE).eval()
app = FastAPI(title="Mental health text classifier")


class Query(BaseModel):
    text: str = Field(max_length=5000)


@torch.no_grad()
def classify(text):
    ids = torch.tensor([encode(tok, [normalize(text)], trunc=TRUNC)[0]], device=DEVICE)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    p = torch.softmax(logits.float(), -1).cpu().numpy()
    probs = {l: round(float(x), 4) for l, x in zip(LABELS, p[0])}
    # same rule as the evaluated pipeline (notebook 05): Suicidal whenever p(Suicidal) >= threshold
    suicide_risk = LABELS[predict_with_threshold(p, THRESHOLD)[0]] == "Suicidal"
    return max(probs, key=probs.get), probs, suicide_risk


@app.post("/api/predict")
def predict(q: Query):
    text = q.text.strip()
    letters = re.findall(r"[^\W\d_]", text)
    if len(letters) < 3:
        raise HTTPException(422, "Please write a few words.")
    if sum(c.isascii() for c in letters) / len(letters) < 0.7:  # the model only saw English
        raise HTTPException(422, "The model understands English only — please write in English.")
    label, probs, suicide_risk = classify(text)
    # UI shows the most likely class as the title; suicide_risk adds a support box even when another class is on top
    return {"label": label, "probs": probs, "suicide_risk": suicide_risk, "suicidal_threshold": THRESHOLD}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
