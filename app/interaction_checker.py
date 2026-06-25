import itertools
import os

import pandas as pd

from .utils import INTERACTIONS_PATH, normalize_drug_name, log_error

_interaction_lookup = None


def _load_interactions():
   
    global _interaction_lookup
    if _interaction_lookup is not None:
        return _interaction_lookup

    if not os.path.exists(INTERACTIONS_PATH):
        log_error(f"drug_interactions.csv not found at {INTERACTIONS_PATH}")
        _interaction_lookup = {}
        return _interaction_lookup

    df = pd.read_csv(INTERACTIONS_PATH)

    lookup = {}
    for _, row in df.iterrows():
        key = frozenset({
            normalize_drug_name(row["Drug_A"]),
            normalize_drug_name(row["Drug_B"]),
        })
        lookup[key] = {
            "severity": row["Severity"],
            "warning": row["Warning"],
        }

    _interaction_lookup = lookup
    return _interaction_lookup


def check_interactions(drugs):
    
    lookup = _load_interactions()
    normalized = [normalize_drug_name(d) for d in drugs]

    interactions_found = []
    for drug1, drug2 in itertools.combinations(normalized, 2):
        match = lookup.get(frozenset({drug1, drug2}))
        if match:
            interactions_found.append({
                "drug_1": drug1,
                "drug_2": drug2,
                "severity": match["severity"],
                "warning": match["warning"],
            })

    return interactions_found
