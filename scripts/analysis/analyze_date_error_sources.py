
import re
from pathlib import Path
from datetime import datetime

import pandas as pd


# ============================================================
# DATE ERROR SOURCE ANALYSIS
# Intelligent Document Understanding - SROIE
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Company_Address_Date_Test_Evaluation"
)

OCR_FILE = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "OCR"
    / "test_ocr_text_psm6.csv"
)

COMPARISON_FILE = INPUT_DIR / "company_address_date_test_comparison.csv"

OUTPUT_DIR = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Date_Error_Source_Analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_iso_date(value):
    value = clean_value(value)

    if not value:
        return ""

    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass

    return ""


def extract_ocr_date_candidates(ocr_text):
    """
    Extract date-like strings from OCR text.
    This is diagnostic only; it does not change model predictions.
    """

    pattern = (
        r"(?<!\d)"
        r"(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})"
        r"(?!\d)"
    )

    raw_candidates = re.findall(pattern, ocr_text)

    candidates = []

    for raw in raw_candidates:
        normalized = normalize_iso_date(raw)

        if normalized:
            candidates.append({
                "Raw": raw,
                "Normalized": normalized
            })

    # Remove duplicate normalized dates while preserving order.
    unique = []
    seen = set()

    for candidate in candidates:
        key = candidate["Normalized"]

        if key not in seen:
            seen.add(key)
            unique.append(candidate)

    return unique


def classify_error(ground_truth, prediction, candidates, ocr_text):

    candidate_dates = [
        item["Normalized"] for item in candidates
    ]

    candidate_raw = [
        item["Raw"] for item in candidates
    ]

    if not ocr_text.strip():
        return (
            "OCR_Text_Empty",
            "OCR output is empty; visual review required."
        )

    if not candidates:
        return (
            "No_Recognized_Date_Candidate",
            "No valid numeric date candidate was identified in OCR text."
        )

    gt_present = ground_truth in candidate_dates
    pred_present = prediction in candidate_dates

    if gt_present and not pred_present:
        return (
            "Possible_Extraction_or_Parsing_Error",
            "Ground-truth date appears in OCR candidates, but predicted date does not."
        )

    if gt_present and pred_present:
        return (
            "Multiple_or_Competing_Date_Candidates",
            "Both ground truth and prediction appear in OCR; candidate selection needs review."
        )

    if not gt_present and pred_present:
        return (
            "Possible_OCR_Recognition_Error",
            "Predicted date appears in OCR, but ground-truth date was not recognized."
        )

    return (
        "Unresolved_Date_Error",
        "OCR candidates do not directly explain the prediction; visual review required."
    )


def main():

    print("=" * 75)
    print("DATE ERROR SOURCE ANALYSIS")
    print("=" * 75)

    if not COMPARISON_FILE.exists():
        raise FileNotFoundError(
            f"Comparison file not found:\n{COMPARISON_FILE}"
        )

    if not OCR_FILE.exists():
        raise FileNotFoundError(
            f"OCR file not found:\n{OCR_FILE}"
        )

    print("\nLoading comparison and OCR files...")

    comparison = pd.read_csv(
        COMPARISON_FILE,
        dtype=str,
        keep_default_na=False
    )

    ocr = pd.read_csv(
        OCR_FILE,
        dtype=str,
        keep_default_na=False
    )

    print("Comparison records:", len(comparison))
    print("OCR records:", len(ocr))

    required_comparison = [
        "Receipt_ID",
        "Date_Ground_Truth",
        "Date_Predicted",
        "Date_Correct",
        "OCR_Text"
    ]

    missing = [
        col for col in required_comparison
        if col not in comparison.columns
    ]

    if missing:
        raise ValueError(
            f"Missing comparison columns: {missing}\n"
            f"Available columns: {comparison.columns.tolist()}"
        )

    required_ocr = ["Receipt_ID", "OCR_Text"]

    missing_ocr = [
        col for col in required_ocr
        if col not in ocr.columns
    ]

    if missing_ocr:
        raise ValueError(
            f"Missing OCR columns: {missing_ocr}"
        )

    # Merge the independently saved OCR file.
    # Use the comparison OCR text as a fallback.
    ocr_lookup = ocr[
        ["Receipt_ID", "OCR_Text"]
    ].copy()

    ocr_lookup = ocr_lookup.rename(
        columns={"OCR_Text": "OCR_Text_Independent"}
    )

    merged = comparison.merge(
        ocr_lookup,
        on="Receipt_ID",
        how="left"
    )

    merged["OCR_Text_Independent"] = (
        merged["OCR_Text_Independent"].fillna("")
    )

    merged["OCR_Text_Used"] = merged.apply(
        lambda row:
        row["OCR_Text_Independent"]
        if row["OCR_Text_Independent"].strip()
        else row["OCR_Text"],
        axis=1
    )

    # Only evaluate records with valid ground truth
    # and an incorrect or missing prediction.
    merged["GT_Normalized"] = merged[
        "Date_Ground_Truth"
    ].apply(normalize_iso_date)

    merged["Prediction_Normalized"] = merged[
        "Date_Predicted"
    ].apply(normalize_iso_date)

    errors = merged[
        (merged["GT_Normalized"] != "")
        &
        (
            merged["Prediction_Normalized"]
            != merged["GT_Normalized"]
        )
    ].copy()

    print("\nValid-ground-truth date errors:", len(errors))

    results = []

    for _, row in errors.iterrows():

        receipt_id = row["Receipt_ID"]
        ground_truth = row["GT_Normalized"]
        prediction = row["Prediction_Normalized"]
        ocr_text = row["OCR_Text_Used"]

        candidates = extract_ocr_date_candidates(ocr_text)

        category, explanation = classify_error(
            ground_truth,
            prediction,
            candidates,
            ocr_text
        )

        results.append({
            "Receipt_ID": receipt_id,
            "Date_Ground_Truth": ground_truth,
            "Date_Predicted": prediction,
            "Date_Source": row.get("Date_Source", ""),
            "OCR_Date_Candidates": " | ".join(
                item["Raw"] for item in candidates
            ),
            "Normalized_OCR_Date_Candidates": " | ".join(
                item["Normalized"] for item in candidates
            ),
            "Ground_Truth_Found_In_OCR": (
                ground_truth
                in [item["Normalized"] for item in candidates]
            ),
            "Prediction_Found_In_OCR": (
                prediction
                in [item["Normalized"] for item in candidates]
            ),
            "OCR_Error_Category": category,
            "Investigation_Notes": explanation,
            "OCR_Text": ocr_text
        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        result_df = result_df.sort_values("Receipt_ID")

    detail_file = OUTPUT_DIR / "date_error_source_details.csv"

    result_df.to_csv(
        detail_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Category summary
    if not result_df.empty:
        category_summary = (
            result_df.groupby("OCR_Error_Category")
            .size()
            .reset_index(name="Receipt_Count")
            .sort_values("Receipt_Count", ascending=False)
        )
    else:
        category_summary = pd.DataFrame(
            columns=["OCR_Error_Category", "Receipt_Count"]
        )

    category_file = OUTPUT_DIR / "date_error_category_summary.csv"

    category_summary.to_csv(
        category_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Text report
    report_file = OUTPUT_DIR / "date_error_source_analysis_report.txt"

    lines = []

    lines.append("=" * 75)
    lines.append("DATE ERROR SOURCE ANALYSIS REPORT")
    lines.append("=" * 75)

    lines.append("")
    lines.append(f"Total comparison receipts: {len(comparison)}")
    lines.append(f"Independent OCR receipts: {len(ocr)}")
    lines.append(f"Valid-ground-truth date errors: {len(result_df)}")

    lines.append("")
    lines.append("ERROR CATEGORY SUMMARY")
    lines.append("-" * 75)

    if category_summary.empty:
        lines.append("No date errors found.")
    else:
        for _, row in category_summary.iterrows():
            lines.append(
                f"{row['OCR_Error_Category']}: "
                f"{row['Receipt_Count']}"
            )

    lines.append("")
    lines.append("INTERPRETATION")
    lines.append("-" * 75)

    lines.append(
        "This analysis compares date predictions with date-like "
        "strings found in OCR text."
    )

    lines.append(
        "A matching OCR candidate can indicate a candidate-selection "
        "or parsing issue, but does not prove the cause."
    )

    lines.append(
        "A missing ground-truth candidate may indicate OCR recognition "
        "difficulty, but visual confirmation is required."
    )

    lines.append(
        "The analysis does not modify, retrain, or tune the V3 date model."
    )

    lines.append(
        "Possible annotation mismatches must be verified against the "
        "original receipt image and source annotation."
    )

    lines.append("")
    lines.append("OUTPUT FILES")
    lines.append("-" * 75)
    lines.append(str(detail_file))
    lines.append(str(category_file))
    lines.append(str(report_file))

    report_file.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("DATE ERROR CATEGORY SUMMARY")
    print("=" * 75)

    if not category_summary.empty:
        print(category_summary.to_string(index=False))

    print("\nFiles created successfully:")
    print(detail_file)
    print(category_file)
    print(report_file)

    print("\nDate error source analysis completed.")


if __name__ == "__main__":
    main()
