# 🩺 AI Drug Interaction Detector

Detects drug interactions from typed medicine names or uploaded prescription
images, using OCR, a rule-based lookup table, an XGBoost ML model, and SHAP
explainability.

## Project structure

```
DRUG DETECTION/
├── main.py                  # FastAPI app — run this
├── requirements.txt
├── README.md
├── data/
│   ├── known_drugs.csv              # vocabulary used to validate OCR/typed input
│   ├── drug_interactions.csv        # rule-based lookup table (real drug names)
│   └── drug_interaction_dataset.csv # ML training data (binary interaction labels)
├── trained_models/          # auto-created — xgboost_model.pkl + drug_vocabulary.json land here
├── uploads/                 # auto-created — prescription images land here
└── app/
    ├── __init__.py
    ├── utils.py              # paths, logging, known-drug validation, feature engineering
    ├── ocr.py                 # image -> raw text
    ├── preprocess.py          # raw text -> candidate medicine words
    ├── interaction_checker.py # rule-based lookup against drug_interactions.csv
    ├── model.py                # loads the trained model, predicts interaction
    ├── explain.py              # SHAP explanation for a prediction
    └── train_model.py          # trains and saves the model
```

`main.py` must stay at the project root. Everything it imports
(`app.ocr`, `app.model`, etc.) lives inside `app/`.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Make sure the Tesseract OCR engine itself is installed (separate from the
   `pytesseract` Python package):
   - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
   - Windows: install from https://github.com/UB-Mannich/tesseract and set
     `pytesseract.pytesseract.tesseract_cmd` in `app/ocr.py` if it's not on PATH.
3. Place the three CSVs in `data/` (see table below).

## Training the model

Run this **from the project root** — not from inside `app/`, and not as
`python train_model.py` (it uses relative imports, so it must run as a module):

```bash
python -m app.train_model
```

This reads `data/drug_interaction_dataset.csv`, drops any drug pairs with
contradictory labels, builds a drug vocabulary, trains the XGBoost model, and
saves both `trained_models/xgboost_model.pkl` and
`trained_models/drug_vocabulary.json`. Re-run this any time the training CSV
changes — both output files get overwritten.

## Running the API

```bash
uvicorn main:app --reload
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health message |
| `/health` | GET | Status check |
| `/predict` | POST | Body: `{"drugs": ["warfarin", "aspirin"]}` — checks all pairs |
| `/upload` | POST | Multipart file upload of a prescription image |

## Data files

| File | Columns | Used by |
|---|---|---|
| `known_drugs.csv` | one column of recognized drug names | `utils.filter_known_drugs` — validates OCR/typed input before it reaches the interaction checker |
| `drug_interactions.csv` | `Drug_A, Drug_B, Severity, Warning` | `interaction_checker.py` — instant rule-based lookups for real drug names |
| `drug_interaction_dataset.csv` | `Drug A, Drug B, Interaction` (0/1) | `train_model.py` — trains the ML model |

## Known limitation — read before relying on the ML predictions

`drug_interaction_dataset.csv` uses synthetic placeholder names
(`Drug_1`...`Drug_100`), not real drug names, and originally contained
contradictory labels for ~24% of its unique pairs (the same pair labeled
both 0 and 1 in different rows — those are dropped during training). After
cleaning, the model still performs close to chance level on a held-out test
set, because drug identity alone carries no real signal in this dataset.

Practically, this means:
- The **rule-based check** (`drug_interactions.csv`) is what's actually doing
  reliable work for real drug names typed into `/predict` or read via OCR.
- The **ML prediction** (`ml_prediction` field in the API response) will
  usually show a `"Not seen during training"` warning for real drug names,
  since the model only knows `Drug_1`...`Drug_100`.

To make the ML layer meaningful for real drugs, retrain it on a dataset that
either uses real drug names consistently, or adds real pharmacological
features (drug class, mechanism of action, enzyme pathway) instead of an
opaque ID.
