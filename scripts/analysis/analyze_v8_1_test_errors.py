
import os
import re
import json
import pandas as pd
import numpy as np


# ============================================================
# V8.1 TEST ERROR INVESTIGATION - CORRECTED VERSION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_OUTPUT = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation"
)

FULL_FILE = os.path.join(
    BASE_OUTPUT,
    "Evaluation",
    "test_full_comparison_v8_1.csv"
)

ERROR_FILE = os.path.join(
    BASE_OUTPUT,
    "Evaluation",
    "test_v8_1_errors.csv"
)

OCR_FILE = os.path.join(
    BASE_OUTPUT,
    "OCR",
    "test_ocr_text_psm6.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_OUTPUT,
    "Error_Investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def safe_number(value):

    if pd.isna(value):
        return None

    try:
        return round(float(value), 2)

    except (ValueError, TypeError):
        return None


def parse_candidates(value):

    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = json.loads(str(value))

        if isinstance(parsed, list):
            return parsed

    except (ValueError, TypeError):
        pass

    return []


def get_top_candidates(value):

    candidates = parse_candidates(value)

    output = []

    for item in candidates:

        if not isinstance(item, dict):
            continue

        try:
            score = float(item.get("Score", -999))
        except (ValueError, TypeError):
            score = -999

        output.append({
            "Line_Number": item.get("Line_Number"),
            "Source_Line": item.get("Source_Line"),
            "Raw_Amount": item.get("Raw_Amount"),
            "Amount": item.get("Amount"),
            "Score": score,
            "Hard_Rejected": item.get("Hard_Rejected"),
            "Reasons": item.get("Reasons")
        })

    output.sort(
        key=lambda x: x["Score"],
        reverse=True
    )

    return output[:5]


def classify_prediction_source(decision):

    decision = safe_text(decision)

    if decision == "V8_1_Selected":
        return "V8_1_Selected"

    if decision.startswith("V6_Fallback"):
        return "V3_Fallback"

    return "Unknown"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("V8.1 TEST ERROR INVESTIGATION - CORRECTED")
print("=" * 75)

for path in [FULL_FILE, OCR_FILE, ERROR_FILE]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

print("\nLoading full comparison...")
full = pd.read_csv(FULL_FILE)

print("Full comparison records:", len(full))

print("\nLoading OCR records...")
ocr = pd.read_csv(OCR_FILE)

print("OCR records:", len(ocr))

print("\nLoading original error file...")
original_errors = pd.read_csv(ERROR_FILE)

print("Original error records:", len(original_errors))


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

required_full_columns = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "V3_Fallback_Total",
    "V8_1_Predicted_Total",
    "V8_1_Decision"
]

required_ocr_columns = [
    "Receipt_ID",
    "OCR_Text",
    "OCR_Status"
]

for column in required_full_columns:

    if column not in full.columns:
        raise KeyError(
            f"Missing column in full comparison: {column}\n"
            f"Available columns: {full.columns.tolist()}"
        )

for column in required_ocr_columns:

    if column not in ocr.columns:
        raise KeyError(
            f"Missing column in OCR file: {column}\n"
            f"Available columns: {ocr.columns.tolist()}"
        )

if full["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate IDs in full comparison.")

if ocr["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate IDs in OCR file.")


# ============================================================
# 4. JOIN OCR DATA
# ============================================================

print("\nJoining OCR records...")

ocr_selected = ocr[
    ["Receipt_ID", "OCR_Text", "OCR_Status"]
].copy()

detailed = full.merge(
    ocr_selected,
    on="Receipt_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

missing_records = detailed[
    detailed["_merge"] != "both"
]

if len(missing_records) > 0:

    print("\nERROR: OCR receipt IDs missing:")
    print(
        missing_records[
            ["Receipt_ID", "_merge"]
        ].to_string(index=False)
    )

    raise ValueError(
        "Some receipt IDs have no matching OCR record."
    )

detailed.drop(columns=["_merge"], inplace=True)

# Empty OCR is valid. Convert NaN to empty string.
detailed["OCR_Text"] = detailed[
    "OCR_Text"
].fillna("").astype(str)

detailed["OCR_Status"] = detailed[
    "OCR_Status"
].fillna("UNKNOWN").astype(str)

detailed["OCR_Empty"] = (
    detailed["OCR_Text"].str.strip() == ""
)

print("Matched OCR records:", len(detailed))
print(
    "Empty OCR text records:",
    int(detailed["OCR_Empty"].sum())
)


# ============================================================
# 5. NORMALIZE NUMERIC VALUES
# ============================================================

detailed["GT_Number"] = detailed[
    "Total_Ground_Truth"
].apply(safe_number)

detailed["V3_Number"] = detailed[
    "V3_Fallback_Total"
].apply(safe_number)

detailed["V8_Number"] = detailed[
    "V8_1_Predicted_Total"
].apply(safe_number)

# Exclude only records with genuinely missing ground truth.
valid = detailed[
    detailed["GT_Number"].notna()
].copy()

print("\nValid ground-truth records:", len(valid))


# ============================================================
# 6. CORRECTNESS AND TRANSITIONS
# ============================================================

valid["V3_Correct"] = (
    valid["GT_Number"] == valid["V3_Number"]
)

valid["V8_Correct"] = (
    valid["GT_Number"] == valid["V8_Number"]
)

valid["Transition"] = np.select(
    [
        valid["V3_Correct"] & valid["V8_Correct"],
        ~valid["V3_Correct"] & ~valid["V8_Correct"],
        valid["V3_Correct"] & ~valid["V8_Correct"],
        ~valid["V3_Correct"] & valid["V8_Correct"]
    ],
    [
        "Correct_in_Both",
        "Incorrect_in_Both",
        "V3_Only_Correct_Regression",
        "V8_1_Only_Correct_Improvement"
    ],
    default="Unknown"
)

# The original comparison should have 124 errors.
errors = valid[
    ~valid["V8_Correct"]
].copy()

print("\nV8.1 error records:", len(errors))

if len(errors) != 124:
    print(
        "WARNING: Expected 124 errors, "
        f"but calculated {len(errors)}."
    )


# ============================================================
# 7. ERROR CLASSIFICATION
# ============================================================

errors["Error_Type"] = np.where(
    errors["V8_Number"].isna(),
    "Missing_Prediction",
    "Incorrect_Prediction"
)

errors["Prediction_Source"] = errors[
    "V8_1_Decision"
].apply(classify_prediction_source)


# ============================================================
# 8. OCR PATTERN ANALYSIS
# ============================================================

PATTERN_GROUPS = {

    "GST_or_Tax": [
        r"\bGST\b",
        r"\bSST\b",
        r"\bTAX\b",
        r"\bINCL\b",
        r"\bINCLUSIVE\b"
    ],

    "Rounding": [
        r"ROUNDING",
        r"ROUND(?:ED)?\s*ADJ",
        r"ROUND(?:ED)?\s*OFF"
    ],

    "Discount_or_Savings": [
        r"DISCOUNT",
        r"SAVINGS",
        r"VOUCHER",
        r"PROMOTION"
    ],

    "Subtotal": [
        r"SUB[\s-]*TOTAL",
        r"SUBTOTAL"
    ],

    "Cash_or_Change": [
        r"CASH",
        r"CHANGE",
        r"TENDER",
        r"AMOUNT\s*PAID",
        r"PAID\s*AMOUNT"
    ],

    "Total_Keywords": [
        r"GRAND\s*TOTAL",
        r"TOTAL\s*PAYABLE",
        r"TOTAL\s*AMOUNT",
        r"NETT\s*TOTAL",
        r"NET\s*TOTAL",
        r"TOTAL\s*SALES"
    ],

    "Possible_OCR_Label_Corruption": [
        r"\b[Il|]OTAL\b",
        r"\bT0TAL\b",
        r"\bFOTAL\b",
        r"\bATTER\b",
        r"INCL[\]\[]"
    ]

}


def detect_patterns(value):

    text = safe_text(value).upper()

    found = []

    for category, patterns in PATTERN_GROUPS.items():

        if any(
            re.search(pattern, text)
            for pattern in patterns
        ):
            found.append(category)

    return found


errors["OCR_Patterns"] = errors[
    "OCR_Text"
].apply(detect_patterns)

for category in PATTERN_GROUPS:

    errors[category] = errors[
        "OCR_Patterns"
    ].apply(
        lambda values: category in values
    )


# ============================================================
# 9. CANDIDATE TRACE ANALYSIS
# ============================================================

candidate_column = None

for column in errors.columns:

    if "candidate" in column.lower() and (
        "analysis" in column.lower()
        or "trace" in column.lower()
    ):
        candidate_column = column
        break

if candidate_column:

    print("\nCandidate analysis column:", candidate_column)

    errors["Top_Candidates"] = errors[
        candidate_column
    ].apply(
        lambda value: json.dumps(
            get_top_candidates(value),
            ensure_ascii=False
        )
    )

    errors["Candidate_Count"] = errors[
        candidate_column
    ].apply(
        lambda value: len(parse_candidates(value))
    )

else:

    print(
        "\nNo candidate analysis column found. "
        "Candidate trace details will be omitted."
    )

    errors["Top_Candidates"] = "[]"
    errors["Candidate_Count"] = 0


# ============================================================
# 10. DECISION-LEVEL PERFORMANCE
# ============================================================

decision_rows = []

for decision, group in valid.groupby(
    "V8_1_Decision",
    dropna=False
):

    total = len(group)

    correct = int(group["V8_Correct"].sum())

    incorrect = total - correct

    decision_rows.append({

        "Decision": decision,
        "Total_Receipts": total,
        "Correct": correct,
        "Incorrect_or_Missing": incorrect,

        "Accuracy_Percent": round(
            correct / total * 100, 2
        ) if total else 0,

        "Error_Rate_Percent": round(
            incorrect / total * 100, 2
        ) if total else 0

    })

decision_summary = pd.DataFrame(decision_rows)


# ============================================================
# 11. ERROR SOURCE SUMMARY
# ============================================================

source_summary = (
    errors.groupby("Prediction_Source")
    .agg(
        Error_Count=("Receipt_ID", "count"),
        Missing_Count=(
            "Error_Type",
            lambda x: (x == "Missing_Prediction").sum()
        ),
        Incorrect_Count=(
            "Error_Type",
            lambda x: (x == "Incorrect_Prediction").sum()
        )
    )
    .reset_index()
)


# ============================================================
# 12. OCR PATTERN SUMMARY
# ============================================================

pattern_rows = []

for category in PATTERN_GROUPS:

    count = int(errors[category].sum())

    pattern_rows.append({

        "OCR_Pattern": category,
        "Error_Receipts": count

    })

pattern_summary = pd.DataFrame(
    pattern_rows
).sort_values(
    "Error_Receipts",
    ascending=False
)


# ============================================================
# 13. TRANSITION SUBSETS
# ============================================================

both_correct = valid[
    valid["Transition"] == "Correct_in_Both"
].copy()

both_wrong = valid[
    valid["Transition"] == "Incorrect_in_Both"
].copy()

regressions = valid[
    valid["Transition"] == "V3_Only_Correct_Regression"
].copy()

improvements = valid[
    valid["Transition"] == "V8_1_Only_Correct_Improvement"
].copy()


# ============================================================
# 14. OUTPUT FILES
# ============================================================

outputs = {

    "detailed_errors":
        "detailed_test_error_analysis.csv",

    "decision_rates":
        "decision_error_rates.csv",

    "source_summary":
        "error_counts_by_prediction_source.csv",

    "pattern_summary":
        "ocr_pattern_error_summary.csv",

    "both_wrong":
        "both_models_incorrect.csv",

    "regressions":
        "v8_1_regression_cases.csv",

    "improvements":
        "v8_1_improvement_cases.csv",

    "both_correct":
        "both_models_correct.csv",

    "all_transitions":
        "all_model_transitions.csv"

}


errors.to_csv(
    os.path.join(OUTPUT_DIR, outputs["detailed_errors"]),
    index=False
)

decision_summary.to_csv(
    os.path.join(OUTPUT_DIR, outputs["decision_rates"]),
    index=False
)

source_summary.to_csv(
    os.path.join(OUTPUT_DIR, outputs["source_summary"]),
    index=False
)

pattern_summary.to_csv(
    os.path.join(OUTPUT_DIR, outputs["pattern_summary"]),
    index=False
)

both_wrong.to_csv(
    os.path.join(OUTPUT_DIR, outputs["both_wrong"]),
    index=False
)

regressions.to_csv(
    os.path.join(OUTPUT_DIR, outputs["regressions"]),
    index=False
)

improvements.to_csv(
    os.path.join(OUTPUT_DIR, outputs["improvements"]),
    index=False
)

both_correct.to_csv(
    os.path.join(OUTPUT_DIR, outputs["both_correct"]),
    index=False
)

valid.to_csv(
    os.path.join(OUTPUT_DIR, outputs["all_transitions"]),
    index=False
)


# ============================================================
# 15. TEXT REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "v8_1_test_error_investigation_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "V8.1 TEST ERROR INVESTIGATION\n"
    )

    file.write("=" * 75 + "\n\n")

    file.write(
        f"Total matched receipts: {len(detailed)}\n"
    )

    file.write(
        f"Valid ground-truth receipts: {len(valid)}\n"
    )

    file.write(
        f"Empty OCR receipts: {int(detailed['OCR_Empty'].sum())}\n"
    )

    file.write(
        f"V8.1 errors: {len(errors)}\n"
    )

    file.write(
        f"Missing predictions: "
        f"{(errors['Error_Type'] == 'Missing_Prediction').sum()}\n"
    )

    file.write(
        f"Incorrect predictions: "
        f"{(errors['Error_Type'] == 'Incorrect_Prediction').sum()}\n\n"
    )

    file.write("MODEL TRANSITIONS\n")
    file.write("-" * 75 + "\n")

    file.write(
        valid["Transition"].value_counts().to_string()
    )

    file.write("\n\nDECISION-LEVEL PERFORMANCE\n")
    file.write("-" * 75 + "\n")

    file.write(
        decision_summary.to_string(index=False)
    )

    file.write("\n\nERROR SOURCE SUMMARY\n")
    file.write("-" * 75 + "\n")

    file.write(
        source_summary.to_string(index=False)
    )

    file.write("\n\nOCR PATTERN SUMMARY\n")
    file.write("-" * 75 + "\n")

    file.write(
        pattern_summary.to_string(index=False)
    )

    file.write("\n\nINTERPRETATION NOTES\n")
    file.write("-" * 75 + "\n")

    file.write(
        "OCR pattern categories can overlap.\n"
    )

    file.write(
        "Keyword presence does not establish the cause of an error.\n"
    )

    file.write(
        "V3 fallback errors are inherited when V8.1 uses fallback.\n"
    )

    file.write(
        "V8.1 selected predictions may also be incorrect.\n"
    )

    file.write(
        "This is diagnostic analysis, not model tuning.\n"
    )


# ============================================================
# 16. FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)

print("\nMODEL TRANSITIONS:")

print(
    valid["Transition"].value_counts().to_string()
)

print("\nERROR TYPES:")

print(
    errors["Error_Type"].value_counts().to_string()
)

print("\nERRORS BY PREDICTION SOURCE:")

print(
    source_summary.to_string(index=False)
)

print("\nDECISION-LEVEL PERFORMANCE:")

print(
    decision_summary.to_string(index=False)
)

print("\nOCR PATTERN SUMMARY:")

print(
    pattern_summary.to_string(index=False)
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nGENERATED FILES:")

for filename in outputs.values():
    print(" -", filename)

print(" - v8_1_test_error_investigation_report.txt")

print("\nAll analysis completed successfully.")
