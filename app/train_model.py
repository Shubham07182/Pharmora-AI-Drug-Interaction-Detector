import numpy as np
import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from .utils import (
    FEATURE_NAMES,
    TRAINING_DATA_PATH,
    MODEL_PATH,
    build_drug_vocabulary,
    save_vocabulary,
    drug_pair_features,
    normalize_drug_name,
    log_info,
    log_error,
)


def load_and_clean_data():
    data = pd.read_csv(TRAINING_DATA_PATH)
    data.columns = ["drug_a", "drug_b", "interaction"]

    data["drug_a"] = data["drug_a"].map(normalize_drug_name)
    data["drug_b"] = data["drug_b"].map(normalize_drug_name)

    data["pair"] = data.apply(
        lambda r: tuple(sorted([r["drug_a"], r["drug_b"]])), axis=1
    )

    label_counts = data.groupby("pair")["interaction"].nunique()
    contradictory_pairs = set(label_counts[label_counts > 1].index)

    if contradictory_pairs:
        log_error(
            f"{len(contradictory_pairs)} of {data['pair'].nunique()} unique "
            f"drug pairs have contradictory labels in the source data "
            f"(labeled both 0 and 1). Dropping them rather than training "
            f"on noise."
        )

    clean = data[~data["pair"].isin(contradictory_pairs)].drop_duplicates(subset="pair")
    log_info(f"Training on {len(clean)} clean rows out of {len(data)} original rows.")
    return clean


def build_features(data, vocab):
    features = [
        drug_pair_features(row["drug_a"], row["drug_b"], vocab)
        for _, row in data.iterrows()
    ]
    return np.array(features)


def main():
    data = load_and_clean_data()

    vocab = build_drug_vocabulary(pd.concat([data["drug_a"], data["drug_b"]]))
    save_vocabulary(vocab)
    log_info(f"Saved vocabulary of {len(vocab)} known drugs.")

    X = build_features(data, vocab)
    y = data["interaction"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,

    subsample=0.8,
    colsample_bytree=0.8,

    random_state=42,

    eval_metric="logloss",

    objective="binary:logistic"
    )
    cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

    scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
    )

    log_info(
    f"5-Fold CV Accuracy: "
    f"{scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%"
    )
    model.fit(X_train, y_train)

    importance = model.feature_importances_

    log_info("\nFeature Importance")

    for feature, score in zip(FEATURE_NAMES, importance):

        log_info(
            f"{feature:<25}"
            f"{score:.4f}"
        )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    log_info("=" * 40)
    log_info("MODEL PERFORMANCE")
    log_info("=" * 40)

    log_info(f"Accuracy : {accuracy*100:.2f}%")
    log_info(f"Precision: {precision*100:.2f}%")
    log_info(f"Recall   : {recall*100:.2f}%")
    log_info(f"F1 Score : {f1*100:.2f}%")

    log_info("\nClassification Report")

    log_info(
    classification_report(
        y_test,
        predictions
    )
)

    log_info(
    "\nConfusion Matrix\n"
)

    log_info(
    str(
        confusion_matrix(
            y_test,
            predictions
        )
    )
    )
    joblib.dump(model, MODEL_PATH)

    log_info(f"\nModel saved to {MODEL_PATH}")
if __name__ == "__main__":
    main()

