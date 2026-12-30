
import os
import re
import json
from decimal import Decimal, InvalidOperation

import pandas as pd
import numpy as np
import pytesseract

from PIL import Image

import sys

# Resolve the project root from scripts/entity_extraction.
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import the original extraction functions.
from rule_based_entity_extraction_v3 import extract_total as extract_total_v3
from rule_based_entity_extraction_v8_1 import extract_total_v8_1


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

# BASE_DIR is configured above.

TEST_IMAGE_DIR = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "images"
)

TEST_ANNOTATION_FILE = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "annotations.jsonl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation"
)

OCR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "OCR")
PREDICTION_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Predictions")
EVALUATION_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Evaluation")

for folder in [
    OCR_OUTPUT_DIR,
    PREDICTION_OUTPUT_DIR,
    EVALUATION_OUTPUT_DIR
]:
    os.makedirs(folder, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

TESSERACT_CONFIG = "--psm 6"


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def safe_text(value):

    if value is None:
        return ""

    return str(value).strip()


def normalize_total(value):

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    text = text.replace("RM", "").replace("$", "")
    text = text.replace(",", "")

    try:
        number = Decimal(text)

        if not number.is_finite():
            return None

        return number.quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError):
        return None


def find_test_images():

    if not os.path.isdir(TEST_IMAGE_DIR):
        raise FileNotFoundError(
            f"Test image directory not found: {TEST_IMAGE_DIR}"
        )

    supported_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
    }

    images = []

    for filename in os.listdir(TEST_IMAGE_DIR):

        extension = os.path.splitext(filename)[1].lower()

        if extension in supported_extensions:

            images.append(
                os.path.join(TEST_IMAGE_DIR, filename)
            )

    images.sort()

    if not images:
        raise ValueError("No test images were found.")

    return images


# ============================================================
# 3. OCR EXTRACTION
# ============================================================

def extract_test_ocr(image_paths):

    print("\n" + "=" * 75)
    print("PHASE 1 - TEST SET OCR EXTRACTION")
    print("=" * 75)

    ocr_records = []

    for index, image_path in enumerate(image_paths, start=1):

        receipt_id = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        try:

            with Image.open(image_path) as image:

                grayscale = image.convert("L")

                ocr_text = pytesseract.image_to_string(
                    grayscale,
                    config=TESSERACT_CONFIG
                )

            ocr_records.append({

                "Receipt_ID": receipt_id,
                "Image_File": os.path.basename(image_path),
                "OCR_Method": "Grayscale_PSM6",
                "OCR_Text": ocr_text,
                "OCR_Status": "SUCCESS"

            })

        except Exception as error:

            raise RuntimeError(
                f"OCR failed for {receipt_id}: {error}"
            ) from error

        if index % 50 == 0 or index == len(image_paths):

            print(
                f"OCR processed: {index}/{len(image_paths)}"
            )

    ocr_df = pd.DataFrame(ocr_records)

    if ocr_df["Receipt_ID"].duplicated().any():
        raise ValueError("Duplicate receipt IDs found in OCR output.")

    ocr_file = os.path.join(
        OCR_OUTPUT_DIR,
        "test_ocr_text_psm6.csv"
    )

    ocr_df.to_csv(ocr_file, index=False)

    print("\nOCR extraction completed.")
    print("Total receipts:", len(ocr_df))
    print("Non-empty OCR:", (ocr_df["OCR_Text"].str.strip() != "").sum())
    print("Empty OCR:", (ocr_df["OCR_Text"].str.strip() == "").sum())
    print("Saved:", ocr_file)

    return ocr_df


# ============================================================
# 4. V3 FALLBACK + V8.1 TEST PREDICTIONS
# ============================================================

def generate_test_predictions(ocr_df):

    print("\n" + "=" * 75)
    print("PHASE 2 - V3 FALLBACK AND V8.1 PREDICTIONS")
    print("=" * 75)

    predictions = []

    for index, row in ocr_df.iterrows():

        receipt_id = row["Receipt_ID"]
        ocr_text = safe_text(row["OCR_Text"])

        # V6 total fallback is V3 total extraction.
        v3_total, v3_source_line, v3_trace = extract_total_v3(
            ocr_text
        )

        # Run the original V8.1 function.
        v8_prediction, v8_decision, v8_candidates = (
            extract_total_v8_1(
                ocr_text,
                v3_total
            )
        )

        predictions.append({

            "Receipt_ID": receipt_id,

            "V3_Fallback_Total": v3_total,
            "V3_Source_Line": v3_source_line,
            "V3_Candidate_Trace": v3_trace,

            "V8_1_Predicted_Total": v8_prediction,
            "V8_1_Decision": v8_decision,

            "V8_1_Candidate_Analysis": json.dumps(
                v8_candidates,
                ensure_ascii=False
            )

        })

        if (index + 1) % 50 == 0 or index + 1 == len(ocr_df):

            print(
                f"Predictions generated: {index + 1}/{len(ocr_df)}"
            )

    predictions_df = pd.DataFrame(predictions)

    if predictions_df["Receipt_ID"].duplicated().any():
        raise ValueError("Duplicate receipt IDs in predictions.")

    # IMPORTANT:
    # Save predictions BEFORE loading test annotations.
    prediction_file = os.path.join(
        PREDICTION_OUTPUT_DIR,
        "test_predictions_v8_1_only.csv"
    )

    predictions_df.to_csv(
        prediction_file,
        index=False
    )

    print("\nPrediction generation completed.")
    print("Total predictions:", len(predictions_df))
    print("Saved:", prediction_file)

    return predictions_df


# ============================================================
# 5. LOAD TEST GROUND TRUTH
# ============================================================

def load_test_ground_truth():

    print("\n" + "=" * 75)
    print("PHASE 3 - LOAD TEST GROUND TRUTH")
    print("=" * 75)

    if not os.path.exists(TEST_ANNOTATION_FILE):
        raise FileNotFoundError(
            f"Test annotations not found: {TEST_ANNOTATION_FILE}"
        )

    records = []

    with open(
        TEST_ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            receipt_id = safe_text(record.get("key", ""))

            entities = record.get("entities", {})

            if not isinstance(entities, dict):
                raise ValueError(
                    f"Unexpected entities format for {receipt_id}"
                )

            records.append({

                "Receipt_ID": receipt_id,
                "Total_Ground_Truth": entities.get("total")

            })

    gt_df = pd.DataFrame(records)

    if gt_df["Receipt_ID"].duplicated().any():
        raise ValueError("Duplicate IDs in test annotations.")

    print("Ground-truth records:", len(gt_df))

    return gt_df


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_predictions(predictions_df, ground_truth_df):

    print("\n" + "=" * 75)
    print("PHASE 4 - FINAL TEST EVALUATION")
    print("=" * 75)

    merged = predictions_df.merge(
        ground_truth_df,
        on="Receipt_ID",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    matched = int((merged["_merge"] == "both").sum())
    prediction_only = int((merged["_merge"] == "left_only").sum())
    annotation_only = int((merged["_merge"] == "right_only").sum())

    print("\nDATASET MATCH CHECK")
    print("-" * 75)
    print("Matched receipts:", matched)
    print("Predictions without annotation:", prediction_only)
    print("Annotations without prediction:", annotation_only)

    if prediction_only or annotation_only:
        raise ValueError(
            "Test prediction IDs and annotation IDs do not match. "
            "Evaluation stopped to prevent misleading results."
        )

    merged.drop(columns=["_merge"], inplace=True)

    merged["GT_Number"] = merged[
        "Total_Ground_Truth"
    ].apply(normalize_total)

    merged["V3_Number"] = merged[
        "V3_Fallback_Total"
    ].apply(normalize_total)

    merged["V8_1_Number"] = merged[
        "V8_1_Predicted_Total"
    ].apply(normalize_total)

    # Missing ground-truth values are excluded.
    valid = merged[merged["GT_Number"].notna()].copy()

    valid["V3_Correct"] = valid.apply(
        lambda row: (
            row["V3_Number"] is not None
            and row["GT_Number"] == row["V3_Number"]
        ),
        axis=1
    )

    valid["V8_1_Correct"] = valid.apply(
        lambda row: (
            row["V8_1_Number"] is not None
            and row["GT_Number"] == row["V8_1_Number"]
        ),
        axis=1
    )

    def calculate_metrics(
        df,
        prediction_column,
        correct_column,
        model_name
    ):

        total_gt = len(df)

        non_empty = int(
            df[prediction_column].notna().sum()
        )

        exact = int(df[correct_column].sum())

        precision = exact / non_empty if non_empty else 0
        recall = exact / total_gt if total_gt else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        return {

            "Model": model_name,
            "Valid_Ground_Truth": total_gt,
            "Non_Empty_Predictions": non_empty,
            "Exact_Matches": exact,

            "Exact_Match_Rate_Percent": round(
                exact / total_gt * 100, 2
            ) if total_gt else 0,

            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4)

        }

    metrics = pd.DataFrame([

        calculate_metrics(
            valid,
            "V3_Number",
            "V3_Correct",
            "V3_Fallback"
        ),

        calculate_metrics(
            valid,
            "V8_1_Number",
            "V8_1_Correct",
            "V8.1"
        )

    ])

    # --------------------------------------------------------
    # V3 vs V8.1 transition analysis
    # --------------------------------------------------------

    both_correct = int(
        (
            valid["V3_Correct"]
            & valid["V8_1_Correct"]
        ).sum()
    )

    both_wrong = int(
        (
            ~valid["V3_Correct"]
            & ~valid["V8_1_Correct"]
        ).sum()
    )

    v3_only_correct = int(
        (
            valid["V3_Correct"]
            & ~valid["V8_1_Correct"]
        ).sum()
    )

    v8_only_correct = int(
        (
            ~valid["V3_Correct"]
            & valid["V8_1_Correct"]
        ).sum()
    )

    transitions = pd.DataFrame([

        {
            "Transition": "Correct in both",
            "Count": both_correct
        },

        {
            "Transition": "Incorrect in both",
            "Count": both_wrong
        },

        {
            "Transition": "V3 only correct",
            "Count": v3_only_correct
        },

        {
            "Transition": "V8.1 only correct",
            "Count": v8_only_correct
        }

    ])

    # --------------------------------------------------------
    # Decision breakdown
    # --------------------------------------------------------

    decisions = (
        merged["V8_1_Decision"]
        .fillna("MISSING")
        .value_counts()
        .rename_axis("Decision")
        .reset_index(name="Count")
    )

    # --------------------------------------------------------
    # Error analysis
    # --------------------------------------------------------

    errors = valid[
        ~valid["V8_1_Correct"]
    ].copy()

    errors["Error_Type"] = np.where(
        errors["V8_1_Number"].isna(),
        "Missing_Prediction",
        "Incorrect_Prediction"
    )

    error_columns = [

        "Receipt_ID",
        "Total_Ground_Truth",
        "V3_Fallback_Total",
        "V8_1_Predicted_Total",
        "V8_1_Decision",
        "Error_Type",
        "V3_Source_Line",
        "V3_Candidate_Trace",
        "V8_1_Candidate_Analysis"

    ]

    errors = errors[error_columns]

    # --------------------------------------------------------
    # Save evaluation outputs
    # --------------------------------------------------------

    merged_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "test_full_comparison_v8_1.csv"
    )

    metrics_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "test_evaluation_metrics_v8_1.csv"
    )

    transitions_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "test_v3_v8_1_transitions.csv"
    )

    decisions_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "test_v8_1_decision_breakdown.csv"
    )

    errors_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "test_v8_1_errors.csv"
    )

    merged.to_csv(merged_file, index=False)
    metrics.to_csv(metrics_file, index=False)
    transitions.to_csv(transitions_file, index=False)
    decisions.to_csv(decisions_file, index=False)
    errors.to_csv(errors_file, index=False)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    v3_accuracy = (
        metrics.loc[
            metrics["Model"] == "V3_Fallback",
            "Exact_Match_Rate_Percent"
        ].iloc[0]
    )

    v8_accuracy = (
        metrics.loc[
            metrics["Model"] == "V8.1",
            "Exact_Match_Rate_Percent"
        ].iloc[0]
    )

    improvement = round(v8_accuracy - v3_accuracy, 2)

    report_file = os.path.join(
        EVALUATION_OUTPUT_DIR,
        "final_v8_1_test_report.txt"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("V8.1 FINAL TEST SET EVALUATION\n")
        file.write("=" * 75 + "\n\n")

        file.write("DATASET\n")
        file.write("-" * 75 + "\n")
        file.write(f"Test predictions: {len(predictions_df)}\n")
        file.write(f"Test annotations: {len(ground_truth_df)}\n")
        file.write(f"Matched receipts: {matched}\n")
        file.write(f"Valid total ground truth: {len(valid)}\n\n")

        file.write("EVALUATION METRICS\n")
        file.write("-" * 75 + "\n")
        file.write(metrics.to_string(index=False))
        file.write("\n\n")

        file.write("V3 VS V8.1 TRANSITIONS\n")
        file.write("-" * 75 + "\n")
        file.write(transitions.to_string(index=False))
        file.write("\n\n")

        file.write("V8.1 DECISION BREAKDOWN\n")
        file.write("-" * 75 + "\n")
        file.write(decisions.to_string(index=False))
        file.write("\n\n")

        file.write("IMPROVEMENT\n")
        file.write("-" * 75 + "\n")
        file.write(
            f"V8.1 change over V3 fallback: {improvement:+.2f} "
            "percentage points\n\n"
        )

        file.write("METHODOLOGY\n")
        file.write("-" * 75 + "\n")

        file.write(
            "OCR was generated from the test images using grayscale "
            "conversion and Tesseract PSM 6.\n"
        )

        file.write(
            "V3 total extraction was executed directly on test OCR "
            "text to generate the V6-equivalent fallback.\n"
        )

        file.write(
            "V8.1 predictions were generated using the original "
            "V8.1 extraction function.\n"
        )

        file.write(
            "Test predictions were saved before test annotations "
            "were loaded for evaluation.\n"
        )

        file.write(
            "Ground-truth totals were used only for final evaluation.\n"
        )

        file.write(
            "The V3 fallback comparison is a baseline comparison, "
            "not an additional model trained on the test set.\n"
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL TEST SET RESULTS")
    print("=" * 75)

    print(metrics.to_string(index=False))

    print("\nV3 vs V8.1 transitions")
    print("-" * 75)
    print(transitions.to_string(index=False))

    print("\nV8.1 decision breakdown")
    print("-" * 75)
    print(decisions.to_string(index=False))

    print("\nV8.1 error records:", len(errors))

    print("\nAccuracy improvement over V3 fallback:")
    print(f"{improvement:+.2f} percentage points")

    print("\nOUTPUT FILES")
    print("-" * 75)

    for path in [
        merged_file,
        metrics_file,
        transitions_file,
        decisions_file,
        errors_file,
        report_file
    ]:
        print(path)

    print("\nV8.1 TEST EVALUATION COMPLETED.")


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("V8.1 UNTOUCHED TEST SET EVALUATION")
    print("=" * 75)

    print("\nChecking input paths...")

    if not os.path.isdir(TEST_IMAGE_DIR):
        raise FileNotFoundError(TEST_IMAGE_DIR)

    if not os.path.isfile(TEST_ANNOTATION_FILE):
        raise FileNotFoundError(TEST_ANNOTATION_FILE)

    image_paths = find_test_images()

    print("Test images found:", len(image_paths))

    # Phase 1: OCR
    ocr_df = extract_test_ocr(image_paths)

    # Phase 2: Generate and save predictions.
    predictions_df = generate_test_predictions(ocr_df)

    # Phase 3: Load annotations only after prediction file is saved.
    ground_truth_df = load_test_ground_truth()

    # Phase 4: Evaluate.
    evaluate_predictions(
        predictions_df,
        ground_truth_df
    )


if __name__ == "__main__":
    main()

