
import os
import re
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

OCR_PATH = (
    "Output/NLP_Entity_Extraction/"
    "Training_OCR_PSM6/training_ocr_text.csv"
)

ANNOTATION_PATH = (
    "Output/NLP_Entity_Extraction/"
    "Annotation_Normalization_V2/"
    "sroie_normalized_annotations_v2.csv"
)

OUTPUT_DIR = (
    "Output/NLP_Entity_Extraction/"
    "Machine_Learning_Baseline_V1"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

ENTITY_THRESHOLDS = {
    "Company": 0.30,
    "Address": 0.25,
    "Date": 0.40,
    "Total": 0.35
}

ENTITY_COLUMNS = {
    "Company": "Company",
    "Address": "Address",
    "Date": "Date_Original",
    "Total": "Total_Original"
}

# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""

    value = str(value).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def normalize_date(value):
    if pd.isna(value):
        return ""

    # Compare date digits, regardless of separators.
    return re.sub(r"\D", "", str(value))


def normalize_amount(value):
    if pd.isna(value):
        return ""

    value = str(value)
    value = re.sub(r"[^0-9.]", "", value)

    try:
        number = float(value)
        return f"{number:.2f}"
    except (ValueError, TypeError):
        return ""


def token_f1(a, b):
    tokens_a = set(normalize_text(a).split())
    tokens_b = set(normalize_text(b).split())

    if not tokens_a or not tokens_b:
        return 0.0

    common = len(tokens_a.intersection(tokens_b))

    precision = common / len(tokens_b)
    recall = common / len(tokens_a)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def similarity_score(candidate, target, entity):
    if not candidate or not target:
        return 0.0

    if entity == "Date":
        candidate_value = normalize_date(candidate)
        target_value = normalize_date(target)

        if not candidate_value or not target_value:
            return 0.0

        return SequenceMatcher(
            None, candidate_value, target_value
        ).ratio()

    if entity == "Total":
        candidate_value = normalize_amount(candidate)
        target_value = normalize_amount(target)

        if candidate_value and target_value:
            if candidate_value == target_value:
                return 1.0

    a = normalize_text(candidate)
    b = normalize_text(target)

    if not a or not b:
        return 0.0

    sequence_score = SequenceMatcher(None, a, b).ratio()
    token_score = token_f1(a, b)

    return 0.6 * sequence_score + 0.4 * token_score


# ============================================================
# OCR CANDIDATE GENERATION
# ============================================================

def generate_candidates(ocr_text, receipt_id):
    if pd.isna(ocr_text):
        return []

    lines = [
        line.strip()
        for line in str(ocr_text).splitlines()
        if line.strip()
    ]

    candidates = []

    for start in range(len(lines)):
        for window_size in (1, 2, 3):
            end = start + window_size

            if end > len(lines):
                continue

            candidate_text = " ".join(lines[start:end])

            candidates.append({
                "Receipt_ID": receipt_id,
                "Candidate_Text": candidate_text,
                "Line_Position": start,
                "Total_Lines": len(lines),
                "Window_Size": window_size
            })

    return candidates


# ============================================================
# NUMERIC FEATURES
# ============================================================

def extract_numeric_features(row):
    text = str(row["Candidate_Text"])

    char_count = len(text)
    words = text.split()
    word_count = len(words)

    digit_count = sum(char.isdigit() for char in text)
    upper_count = sum(char.isupper() for char in text)

    digit_ratio = digit_count / max(char_count, 1)
    uppercase_ratio = upper_count / max(char_count, 1)

    lower = text.lower()

    date_flag = int(bool(
        re.search(
            r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b",
            text
        )
    ))

    amount_flag = int(bool(
        re.search(r"\d+[.,]\d{2}", text)
    ))

    currency_flag = int(bool(
        re.search(r"\b(rm|myr|usd)\b|[$€£]",
                  lower)
    ))

    address_flag = int(any(
        word in lower
        for word in [
            "jalan", "street", "road", "lorong",
            "taman", "block", "no.", "johor",
            "kuala", "selangor", "penang"
        ]
    ))

    company_flag = int(any(
        word in lower
        for word in [
            "sdn", "bhd", "enterprise", "trading",
            "company", "limited", "plc"
        ]
    ))

    position = (
        row["Line_Position"] /
        max(row["Total_Lines"], 1)
    )

    return [
        char_count,
        word_count,
        digit_ratio,
        uppercase_ratio,
        row["Window_Size"],
        position,
        date_flag,
        amount_flag,
        currency_flag,
        address_flag,
        company_flag
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MACHINE LEARNING BASELINE - V2")
    print("Efficient SGD Logistic Regression")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading OCR data...")

    ocr_df = pd.read_csv(OCR_PATH)

    print("OCR records:", len(ocr_df))

    print("\nLoading normalized annotations...")

    annotation_df = pd.read_csv(ANNOTATION_PATH)

    print("Annotation records:", len(annotation_df))

    required_ocr = {
        "Receipt_ID", "OCR_Text"
    }

    required_annotations = {
        "Receipt_ID",
        "Company",
        "Address",
        "Date_Original",
        "Total_Original"
    }

    if not required_ocr.issubset(ocr_df.columns):
        raise ValueError(
            "OCR file is missing required columns: "
            + str(required_ocr - set(ocr_df.columns))
        )

    if not required_annotations.issubset(annotation_df.columns):
        raise ValueError(
            "Annotation file is missing required columns: "
            + str(required_annotations - set(annotation_df.columns))
        )

    merged = ocr_df.merge(
        annotation_df,
        on="Receipt_ID",
        how="inner"
    )

    print("\nMatched receipts:", len(merged))

    # --------------------------------------------------------
    # GENERATE CANDIDATES
    # --------------------------------------------------------

    print("\nGenerating OCR candidates...")

    candidate_records = []

    for _, receipt in merged.iterrows():

        candidates = generate_candidates(
            receipt["OCR_Text"],
            receipt["Receipt_ID"]
        )

        for candidate in candidates:
            candidate_records.append(candidate)

    candidates_df = pd.DataFrame(candidate_records)

    print("Candidate examples:", len(candidates_df))

    if candidates_df.empty:
        raise ValueError("No OCR candidates were generated.")

    # --------------------------------------------------------
    # GENERATE WEAK LABELS
    # --------------------------------------------------------

    print("\nGenerating weak labels...")

    candidates_df["Label"] = "Other"
    candidates_df["Best_Similarity"] = 0.0

    annotation_lookup = (
        merged.set_index("Receipt_ID").to_dict("index")
    )

    for receipt_id, group in candidates_df.groupby("Receipt_ID"):

        annotation = annotation_lookup[receipt_id]

        for entity, annotation_column in ENTITY_COLUMNS.items():

            target = annotation.get(annotation_column)

            if pd.isna(target) or str(target).strip() == "":
                continue

            scores = []

            for index in group.index:

                candidate_text = candidates_df.at[
                    index, "Candidate_Text"
                ]

                score = similarity_score(
                    candidate_text,
                    str(target),
                    entity
                )

                scores.append((index, score))

            if not scores:
                continue

            best_index, best_score = max(
                scores,
                key=lambda item: item[1]
            )

            threshold = ENTITY_THRESHOLDS[entity]

            if best_score >= threshold:

                current_score = candidates_df.at[
                    best_index, "Best_Similarity"
                ]

                # Keep the strongest weak label if
                # one candidate matches multiple entities.
                if best_score > current_score:

                    candidates_df.at[
                        best_index, "Label"
                    ] = entity

                    candidates_df.at[
                        best_index, "Best_Similarity"
                    ] = best_score

    print("\nClass distribution:")
    print(candidates_df["Label"].value_counts())

    candidates_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ml_candidate_weak_labels.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # FEATURE PREPARATION
    # --------------------------------------------------------

    print("\nPreparing candidate features...")

    numeric_features = np.array(
        [
            extract_numeric_features(row)
            for _, row in candidates_df.iterrows()
        ],
        dtype=np.float32
    )

    labels = candidates_df["Label"].values
    groups = candidates_df["Receipt_ID"].values

    # Split by receipt, not by individual candidate.
    # This prevents candidates from the same receipt
    # appearing in both training and validation.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_indices, validation_indices = next(
        splitter.split(
            candidates_df,
            labels,
            groups
        )
    )

    train_df = candidates_df.iloc[train_indices].copy()
    validation_df = candidates_df.iloc[
        validation_indices
    ].copy()

    y_train = labels[train_indices]
    y_validation = labels[validation_indices]

    print("\nTraining candidates:", len(train_df))
    print("Validation candidates:", len(validation_df))

    print(
        "Training receipts:",
        train_df["Receipt_ID"].nunique()
    )

    print(
        "Validation receipts:",
        validation_df["Receipt_ID"].nunique()
    )

    print("\nTraining class distribution:")
    print(pd.Series(y_train).value_counts())

    print("\nValidation class distribution:")
    print(pd.Series(y_validation).value_counts())

    # --------------------------------------------------------
    # TF-IDF FEATURES
    # --------------------------------------------------------

    print("\nBuilding character TF-IDF features...")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32
    )

    X_train_text = vectorizer.fit_transform(
        train_df["Candidate_Text"].fillna("")
    )

    X_validation_text = vectorizer.transform(
        validation_df["Candidate_Text"].fillna("")
    )

    # --------------------------------------------------------
    # NUMERIC FEATURES
    # --------------------------------------------------------

    scaler = MaxAbsScaler()

    X_train_numeric = scaler.fit_transform(
        numeric_features[train_indices]
    )

    X_validation_numeric = scaler.transform(
        numeric_features[validation_indices]
    )

    X_train = hstack(
        [
            X_train_text,
            csr_matrix(X_train_numeric)
        ],
        format="csr"
    )

    X_validation = hstack(
        [
            X_validation_text,
            csr_matrix(X_validation_numeric)
        ],
        format="csr"
    )

    print("\nTraining matrix:", X_train.shape)
    print("Validation matrix:", X_validation.shape)

    # --------------------------------------------------------
    # TRAIN SGD LOGISTIC REGRESSION
    # --------------------------------------------------------

    print("\nTraining SGD Logistic Regression...")
    print("This is the faster sparse-data training method.")

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        max_iter=30,
        tol=0.001,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        learning_rate="optimal",
        average=True
    )

    model.fit(X_train, y_train)

    print("\nModel training completed.")

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nGenerating validation predictions...")

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_validation,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    report = classification_report(
        y_validation,
        predictions,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=model.classes_
    )

    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification report:")
    print(report)

    print("\nConfusion matrix:")
    print("Class order:", list(model.classes_))
    print(matrix)

    # --------------------------------------------------------
    # SAVE VALIDATION PREDICTIONS
    # --------------------------------------------------------

    validation_output = validation_df[
        [
            "Receipt_ID",
            "Candidate_Text",
            "Label",
            "Best_Similarity"
        ]
    ].copy()

    validation_output["Predicted_Label"] = predictions

    validation_output.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ml_validation_predictions.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_package = {
        "model": model,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "numeric_feature_count": numeric_features.shape[1],
        "classes": list(model.classes_),
        "entity_thresholds": ENTITY_THRESHOLDS,
        "entity_columns": ENTITY_COLUMNS,
        "description": (
            "Character TF-IDF and numeric-feature "
            "candidate classifier trained using weak labels."
        )
    }

    model_path = os.path.join(
        OUTPUT_DIR,
        "ml_entity_classifier_sgd.joblib"
    )

    joblib.dump(model_package, model_path)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "ml_baseline_evaluation_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("MACHINE LEARNING BASELINE - V2\n")
        file.write("=" * 60 + "\n\n")

        file.write(
            "Method: SGD Logistic Regression\n"
        )

        file.write(
            "Features: Character TF-IDF + numeric features\n"
        )

        file.write(
            "Labels: Weak labels generated by approximate "
            "matching against training annotations\n\n"
        )

        file.write(
            f"Total candidates: {len(candidates_df)}\n"
        )

        file.write(
            f"Training candidates: {len(train_df)}\n"
        )

        file.write(
            f"Validation candidates: {len(validation_df)}\n\n"
        )

        file.write(
            f"Accuracy: {accuracy:.4f}\n"
        )

        file.write(
            f"Weighted precision: {precision:.4f}\n"
        )

        file.write(
            f"Weighted recall: {recall:.4f}\n"
        )

        file.write(
            f"Weighted F1-score: {f1:.4f}\n\n"
        )

        file.write("CLASSIFICATION REPORT\n")
        file.write(report)

        file.write("\nCONFUSION MATRIX\n")
        file.write(
            "Class order: " + str(list(model.classes_)) + "\n"
        )

        file.write(str(matrix))

        file.write(
            "\n\nIMPORTANT LIMITATION:\n"
        )

        file.write(
            "These are candidate-level validation metrics "
            "against automatically generated weak labels. "
            "They are not end-to-end entity extraction "
            "accuracy and must not be compared directly "
            "with the V8.1 exact-match test results.\n"
        )

    summary = {
        "method": "SGD Logistic Regression",
        "total_candidates": int(len(candidates_df)),
        "training_candidates": int(len(train_df)),
        "validation_candidates": int(len(validation_df)),
        "training_receipts": int(
            train_df["Receipt_ID"].nunique()
        ),
        "validation_receipts": int(
            validation_df["Receipt_ID"].nunique()
        ),
        "accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "classes": list(model.classes_),
        "label_distribution": {
            str(k): int(v)
            for k, v in candidates_df[
                "Label"
            ].value_counts().items()
        }
    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "ml_baseline_summary.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("MACHINE LEARNING BASELINE COMPLETED")
    print("=" * 70)

    print("\nSaved output folder:")
    print(OUTPUT_DIR)

    print("\nSaved files:")
    print("- ml_candidate_weak_labels.csv")
    print("- ml_validation_predictions.csv")
    print("- ml_entity_classifier_sgd.joblib")
    print("- ml_baseline_evaluation_report.txt")
    print("- ml_baseline_summary.json")


if __name__ == "__main__":
    main()
