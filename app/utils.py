import os
import json
import logging

import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "trained_models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

KNOWN_DRUGS_PATH = os.path.join(DATA_DIR, "known_drugs.csv")
INTERACTIONS_PATH = os.path.join(DATA_DIR, "drug_interactions.csv")
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "drug_interaction_dataset.csv")

MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_model.pkl")
VOCAB_PATH = os.path.join(MODELS_DIR, "drug_vocabulary.json")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

ensure_dir(MODELS_DIR)
ensure_dir(UPLOADS_DIR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger("drug_interaction_detector")


def log_error(msg):
    _logger.error(msg)


def log_info(msg):
    _logger.info(msg)


def normalize_drug_name(name):
   
    return str(name).strip().lower()


_known_drugs_cache = None


def load_known_drugs():
   
    global _known_drugs_cache
    if _known_drugs_cache is not None:
        return _known_drugs_cache

    if not os.path.exists(KNOWN_DRUGS_PATH):
        log_error(f"known_drugs.csv not found at {KNOWN_DRUGS_PATH}")
        _known_drugs_cache = set()
        return _known_drugs_cache

    df = pd.read_csv(KNOWN_DRUGS_PATH)
    column = df.columns[0]  
    _known_drugs_cache = {normalize_drug_name(v) for v in df[column].dropna()}
    return _known_drugs_cache


def filter_known_drugs(candidate_words):
    known = load_known_drugs()
    if not known:
        log_error("Known-drug list is empty -- skipping validation filter.")
        return candidate_words
    return [w for w in candidate_words if normalize_drug_name(w) in known]


_known_drugs_display_cache = None


def load_known_drugs_display():
   
    global _known_drugs_display_cache
    if _known_drugs_display_cache is not None:
        return _known_drugs_display_cache

    if not os.path.exists(KNOWN_DRUGS_PATH):
        log_error(f"known_drugs.csv not found at {KNOWN_DRUGS_PATH}")
        _known_drugs_display_cache = []
        return _known_drugs_display_cache

    df = pd.read_csv(KNOWN_DRUGS_PATH)
    column = df.columns[0]
    _known_drugs_display_cache = [str(v).strip() for v in df[column].dropna()]
    return _known_drugs_display_cache

FEATURE_NAMES = [
    "drug_a_id",
    "drug_b_id",
    "id_distance",
    "same_drug",
]
UNKNOWN_DRUG_ID = -1 


def build_drug_vocabulary(drug_names):
    
    unique_names = sorted({normalize_drug_name(d) for d in drug_names})
    return {name: idx for idx, name in enumerate(unique_names)}


def save_vocabulary(vocab, path=VOCAB_PATH):
    with open(path, "w") as f:
        json.dump(vocab, f)


def load_vocabulary(path=VOCAB_PATH):
    if not os.path.exists(path):
        log_error(f"Drug vocabulary not found at {path}. Train the model first.")
        return {}
    with open(path) as f:
        return json.load(f)


def encode_drug(name, vocab):
    
    return vocab.get(normalize_drug_name(name), UNKNOWN_DRUG_ID)


def drug_pair_features(drug1, drug2, vocab):
    

    drug1 = normalize_drug_name(drug1)
    drug2 = normalize_drug_name(drug2)

    id1 = encode_drug(drug1, vocab)
    id2 = encode_drug(drug2, vocab)

    low = min(id1, id2)
    high = max(id1, id2)

    features = [
        low,
        high,
        abs(id1 - id2),
        int(id1 == id2),
        len(drug1),
        len(drug2),
        abs(len(drug1) - len(drug2)),
        int(id1 != UNKNOWN_DRUG_ID),
        int(id2 != UNKNOWN_DRUG_ID)
    ]

    return features
