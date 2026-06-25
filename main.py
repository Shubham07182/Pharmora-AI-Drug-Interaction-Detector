import os
import shutil
from typing import List

import pytesseract
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.file_extractor import extract_text_from_file
from app.preprocess import extract_medicine_names
from app.interaction_checker import check_interactions
from app.model import predict_interaction
from app.explain import explain_prediction
from app.utils import (
    UPLOADS_DIR,
    load_known_drugs,
    load_known_drugs_display,
    filter_known_drugs,
    normalize_drug_name,
)

app = FastAPI(
    title="AI Drug Interaction Detector",
    description="Detects dangerous drug interactions using AI and OCR",
    version="1.0",
)
from rapidfuzz import process, fuzz

DISPLAY_DRUGS = load_known_drugs_display()

@app.get("/suggest")
def suggest(query: str):

    query = query.strip().lower()

    if len(query) < 2:
        return {"suggestions": []}

    prefix = [
        drug
        for drug in DISPLAY_DRUGS
        if drug.lower().startswith(query)
    ]

    if prefix:
        return {"suggestions": prefix[:10]}

    matches = process.extract(
        query,
        DISPLAY_DRUGS,
        scorer=fuzz.WRatio,
        score_cutoff=75,
        limit=10
    )

    return {
        "suggestions": [m[0] for m in matches]
    }
class DrugRequest(BaseModel):
    drugs: List[str]


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/", response_class=HTMLResponse)
def home():
    
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse(
            "<h1>UI not found</h1><p>Expected static/index.html in the project root.</p>",
            status_code=500,
        )
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health_check():
    return {"status": "OK"}


def _build_ml_predictions(interactions):
    ml_predictions = []
    for interaction in interactions:
        prediction = predict_interaction(interaction["drug_1"], interaction["drug_2"])
        explanation = explain_prediction(interaction["drug_1"], interaction["drug_2"])
        ml_predictions.append({
            "drug_pair": [interaction["drug_1"], interaction["drug_2"]],
            "ml_prediction": prediction,
            "shap_explanation": explanation,
        })
    return ml_predictions


@app.post("/predict")
def predict_from_names(request: DrugRequest):
    drugs = [normalize_drug_name(d) for d in request.drugs]

    known = load_known_drugs()
    unrecognized = [d for d in drugs if known and d not in known]

    interactions = check_interactions(drugs)
    ml_predictions = _build_ml_predictions(interactions)

    response = {
        "entered_drugs": drugs,
        "interactions_found": interactions,
        "ml_predictions": ml_predictions,
    }
    if unrecognized:
        response["unrecognized_drugs"] = unrecognized
    return response


@app.post("/upload")
async def upload_prescription(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOADS_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        extracted_text = extract_text_from_file(file_path)
    except ValueError as e:
        
        raise HTTPException(status_code=400, detail=str(e))
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=(
                "Tesseract OCR engine not found on this machine. Install it "
                "and make sure it's on PATH, or set "
                "pytesseract.pytesseract.tesseract_cmd in app/ocr.py to its "
                "install location (e.g. "
                "C:\\Program Files\\Tesseract-OCR\\tesseract.exe on Windows)."
            ),
        )

    candidate_words = extract_medicine_names(extracted_text)

    medicines = filter_known_drugs(candidate_words)

    interactions = check_interactions(medicines)
    ml_predictions = _build_ml_predictions(interactions)

    return {
        "filename": file.filename,
        "raw_text": extracted_text,
        "detected_medicines": medicines,
        "interactions_found": interactions,
        "ml_predictions": ml_predictions,
    }
