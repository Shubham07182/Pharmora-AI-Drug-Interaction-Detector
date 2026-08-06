# Pharmora — AI Drug Interaction Detector
# FastAPI app served with Uvicorn, with Tesseract OCR + a trained XGBoost model baked in.

FROM python:3.11-slim

# --- System dependencies ---
# tesseract-ocr: required by pytesseract for reading prescription images (app/ocr.py)
# libgomp1: required at runtime by xgboost
# libgl1: common requirement for OpenCV/image-processing libs pulled in via OCR preprocessing
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python dependencies (cached separately from source for faster rebuilds) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- App source ---
COPY . .

# uploads/ and trained_models/ are runtime/auto-created dirs per the README (not committed to git)
RUN mkdir -p uploads trained_models

# Train the model at build time, from the project root, as a module (required — see README).
# This bakes trained_models/xgboost_model.pkl + drug_vocabulary.json into the image so the
# container doesn't need to train on every cold start on Render's ephemeral filesystem.
RUN python -m app.train_model

# Render injects $PORT at runtime; default kept for local `docker run`.
ENV PORT=8000
EXPOSE 8000

# Basic container-level healthcheck hitting the app's own /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8000)}/health')" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
