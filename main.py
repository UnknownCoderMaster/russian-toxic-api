# from fastapi import FastAPI
# from pydantic import BaseModel
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
# import torch.nn.functional as F

# app = FastAPI()

# # Load model and tokenizer
# MODEL_NAME = "unitary/toxic-bert"
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# # Class names according to model config
# CLASSES = ["non_toxic", "toxic"]

# class Comment(BaseModel):
#     text: str

# @app.post("/check")
# def classify(comment: Comment):
#     inputs = tokenizer(comment.text, return_tensors="pt", truncation=True, padding=True)
#     with torch.no_grad():
#         outputs = model(**inputs)
#         probs = F.softmax(outputs.logits, dim=1).squeeze().tolist()
#     return {cls: round(prob, 3) for cls, prob in zip(CLASSES, probs)}

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

app = FastAPI()
MODEL_NAME = "s-nlp/russian_toxicity_classifier"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

class Comment(BaseModel):
    text: str

@app.post("/check")
def classify(comment: Comment):
    inputs = tokenizer(
        comment.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=1).squeeze().tolist()
    result = {
        "non_toxic": round(probs[0], 3),
        "toxic": round(probs[1], 3),
    }
    return result