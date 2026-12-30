
from pathlib import Path
import re
import pandas as pd

try:
    from rapidfuzz import fuzz
except ImportError:
    raise SystemExit(
        "rapidfuzz is not installed. Run:\n"
        "pip install rapidfuzz"
    )

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Company_Address_Date_Test_Evaluation"
    / "company_address_date_test_errors.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Company_Address_Error_Source_Analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_FILE = OUTPUT_DIR / "company_address_error_source_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "company_address_error_category_summary.csv"
REPORT_FILE = OUTPUT_DIR / "company_address_error_source_report.txt"

# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""

    value = str(value).upper()
    value = re.sub(r"[^A-Z0-9]+", "", value)

    return value


def best_partial_similarity(ground_truth, ocr_text):
    gt = normalize_text(ground_truth)
    ocr = normalize_text(ocr_text)

    if not gt or not ocr:
        return 0.0

    return float(fuzz.partial_ratio(gt, ocr))


def best_line_similarity(ground_truth, ocr_text):
    gt = normalize_text(ground_truth)

    if not gt or pd.isna(ocr_text):
        return 0.0

    lines = [
        normalize_text(line)
        for line in str(ocr_text).splitlines()
    ]

    lines = [line for line in lines if line]

    if not lines:
        return 0.0

    return max(
        float(fuzz.ratio(gt, line))
        for line in lines
    )


# ============================================================
# 3. ERROR CLASSIFICATION
# ============================================================

def classify_error(row):
    prediction = row["Prediction"]

    if pd.isna(prediction) or not str(prediction).strip():
        if not str(row["OCR_Text"]).strip():
            return "Empty_OCR_Output"

        if row["OCR_Partial_Similarity"] >= 90:
            return "Correct_Text_Likely_In_OCR_But_Not_Extracted"

        if row["OCR_Partial_Similarity"] >= 75:
            return "Possible_Extraction_or_OCR_Quality_Error"

        return "No_Strong_Ground_Truth_Match_In_OCR"

    if not str(row["OCR_Text"]).strip():
        return "Empty_OCR_Output"

    if row["OCR_Partial_Similarity"] >= 90:
        return "Strong_OCR_Support_Possible_Extraction_Error"

    if row["OCR_Partial_Similarity"] >= 75:
        return "Partial_OCR_Support_Possible_Extraction_Error"

    return "Weak_OCR_Support_Possible_OCR_or_Layout_Error"


# ============================================================
# 4. LOAD ERROR RECORDS
# ============================================================

print("=" * 75)
print("COMPANY AND ADDRESS ERROR SOURCE ANALYSIS")
print("=" * 75)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nLoaded error records:", len(df))

required_columns = [
    "Receipt_ID",
    "Entity",
    "Ground_Truth",
    "Prediction",
    "Fuzzy_Similarity_Percent",
    "OCR_Text",
    "Source_Trace"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Keep Company and Address only.
df = df[
    df["Entity"].isin(["Company", "Address"])
].copy()

print("Company and Address error records:", len(df))

# ============================================================
# 5. CALCULATE OCR SUPPORT
# ============================================================

print("\nCalculating OCR text similarity...")

df["OCR_Partial_Similarity"] = df.apply(
    lambda row: best_partial_similarity(
        row["Ground_Truth"],
        row["OCR_Text"]
    ),
    axis=1
)

df["OCR_Best_Line_Similarity"] = df.apply(
    lambda row: best_line_similarity(
        row["Ground_Truth"],
        row["OCR_Text"]
    ),
    axis=1
)

df["Prediction_Is_Missing"] = (
    df["Prediction"].isna()
    | df["Prediction"].astype(str).str.strip().eq("")
)

df["OCR_Is_Empty"] = (
    df["OCR_Text"].isna()
    | df["OCR_Text"].astype(str).str.strip().eq("")
)

# ============================================================
# 6. CLASSIFY EACH ERROR
# ============================================================

df["Diagnostic_Category"] = df.apply(
    classify_error,
    axis=1
)

# ============================================================
# 7. SAVE DETAILED RECORDS
# ============================================================

df.to_csv(
    DETAIL_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 8. CATEGORY SUMMARY
# ============================================================

summary = (
    df.groupby(
        ["Entity", "Diagnostic_Category"],
        dropna=False
    )
    .size()
    .reset_index(name="Receipt_Count")
)

summary["Percentage_Within_Entity"] = (
    summary.groupby("Entity")["Receipt_Count"]
    .transform(lambda x: x / x.sum() * 100)
)

summary = summary.sort_values(
    ["Entity", "Receipt_Count"],
    ascending=[True, False]
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 9. ENTITY METRICS
# ============================================================

metric_rows = []

for entity in ["Company", "Address"]:

    group = df[df["Entity"] == entity]

    total = len(group)

    missing = int(group["Prediction_Is_Missing"].sum())

    nonempty = total - missing

    high_ocr_support = int(
        (group["OCR_Partial_Similarity"] >= 90).sum()
    )

    moderate_ocr_support = int(
        (
            (group["OCR_Partial_Similarity"] >= 75)
            & (group["OCR_Partial_Similarity"] < 90)
        ).sum()
    )

    low_ocr_support = int(
        (group["OCR_Partial_Similarity"] < 75).sum()
    )

    metric_rows.append({
        "Entity": entity,
        "Error_Records": total,
        "Missing_Predictions": missing,
        "Incorrect_Nonempty_Predictions": nonempty,
        "OCR_Similarity_90_or_Above": high_ocr_support,
        "OCR_Similarity_75_to_89": moderate_ocr_support,
        "OCR_Similarity_Below_75": low_ocr_support,
        "Mean_OCR_Partial_Similarity": round(
            group["OCR_Partial_Similarity"].mean(), 2
        )
    })

metrics = pd.DataFrame(metric_rows)

# ============================================================
# 10. GENERATE TEXT REPORT
# ============================================================

report = []

report.append("=" * 75)
report.append("COMPANY AND ADDRESS ERROR SOURCE ANALYSIS")
report.append("INTELLIGENT DOCUMENT UNDERSTANDING")
report.append("=" * 75)

report.append("")
report.append("INPUT FILE")
report.append(str(INPUT_FILE))

report.append("")
report.append("TOTAL ERROR RECORDS")
report.append(str(len(df)))

report.append("")
report.append("ENTITY METRICS")
report.append("-" * 75)
report.append(metrics.to_string(index=False))

report.append("")
report.append("DIAGNOSTIC CATEGORY SUMMARY")
report.append("-" * 75)
report.append(summary.to_string(index=False))

report.append("")
report.append("INTERPRETATION")
report.append("-" * 75)

report.append(
    "OCR partial similarity measures how closely the ground-truth "
    "entity resembles any portion of the complete OCR text."
)

report.append(
    "A high similarity indicates that similar text may be present "
    "in the OCR output. It does not prove that the exact entity "
    "was correctly recognized or that extraction alone caused "
    "the error."
)

report.append(
    "A low similarity may indicate OCR recognition problems, "
    "layout problems, missing text, or differences between the "
    "annotation and OCR representation."
)

report.append(
    "The diagnostic categories are investigative indicators, "
    "not verified root causes."
)

report.append(
    "The held-out test set is used only for error analysis. "
    "Do not tune the final extraction model using these results "
    "and then report the same test set as independent evaluation."
)

report.append("")
report.append("OUTPUT FILES")
report.append(str(DETAIL_FILE))
report.append(str(SUMMARY_FILE))
report.append(str(REPORT_FILE))

report.append("")
report.append("=" * 75)
report.append("END OF REPORT")
report.append("=" * 75)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print("\nENTITY METRICS")
print("-" * 75)
print(metrics.to_string(index=False))

print("\nDIAGNOSTIC CATEGORY SUMMARY")
print("-" * 75)
print(summary.to_string(index=False))

print("\nFILES SAVED")
print(DETAIL_FILE)
print(SUMMARY_FILE)
print(REPORT_FILE)

print("\nCompany and Address error analysis completed successfully.")
