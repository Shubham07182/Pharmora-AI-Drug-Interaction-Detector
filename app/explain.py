

import os

import joblib
import numpy as np
import shap

from .utils import (
    MODEL_PATH,
    FEATURE_NAMES,
    UNKNOWN_DRUG_ID,
    load_vocabulary,
    drug_pair_features,
    encode_drug,
    log_error,
)

_model = None
_explainer = None
_vocab = None


def _load():
    
    global _model, _explainer, _vocab

    if _model is not None:
        return True

    if not os.path.exists(MODEL_PATH):
        log_error(f"No trained model found at {MODEL_PATH}.")
        return False

    _model = joblib.load(MODEL_PATH)
    _explainer = shap.Explainer(_model)
    _vocab = load_vocabulary()
    return True


def explain_prediction(drug1, drug2):
    
    if not _load():
        return {"message": "Model not trained yet"}

    if not _vocab:
        return {"message": "Drug vocabulary not found retrain the model"}

    features = np.array(drug_pair_features(drug1, drug2, _vocab)).reshape(1, -1)
    shap_values = _explainer(features)

    explanations = [
        {"feature": name, "impact": round(float(value), 3)}
        for name, value in zip(FEATURE_NAMES, shap_values.values[0])
    ]

    
    unseen = [d for d in (drug1, drug2) if encode_drug(d, _vocab) == UNKNOWN_DRUG_ID]
    if unseen:
        explanations.append({
            "note": f"  "
        })

    return explanations
