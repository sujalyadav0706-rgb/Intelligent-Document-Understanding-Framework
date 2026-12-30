
import os
import pandas as pd

print("=" * 75)
print("V8.1 IMPROVEMENT INVESTIGATION")
print("=" * 75)

BASE = r"Output\NLP_Entity_Extraction"

V8_PATH = (
    BASE
    + r"\Rule_Based_Baseline_V8"
    + r"\training_total_comparison_v8.csv"
)

V8_1_PATH = (
    BASE
    + r"\Rule_Based_Baseline_V8_1"
    + r"\training_total_comparison_v8_1.csv"
)

IMPROVED_PATH = (
    BASE
    + r"\V8_vs_V8_1_Comparison"
    + r"\v8_1_improved_receipts.csv"
)

OUTPUT_DIR = BASE + r"\V8_vs_V8_1_Comparison"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. LOAD FILES
# ------------------------------------------------------------

print("\nLoading improved receipt IDs...")
improved = pd.read_csv(IMPROVED_PATH)

print("Improved receipts:", len(improved))

print("\nLoading V8...")
v8 = pd.read_csv(V8_PATH)

print("V8 records:", len(v8))

print("\nLoading V8.1...")
v8_1 = pd.read_csv(V8_1_PATH)

print("V8.1 records:", len(v8_1))

# ------------------------------------------------------------
# 2. SELECT ONLY RECEIPT IDS FROM IMPROVED FILE
# ------------------------------------------------------------

receipt_ids = improved[["Receipt_ID"]].copy()

# ------------------------------------------------------------
# 3. CHECK REQUIRED SOURCE COLUMNS
# ------------------------------------------------------------

v8_required = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "Total_V8_Predicted",
    "Total_V8_Source",
    "Total_V8_Source_Line",
    "Total_V8_Raw_Amount",
    "Total_V8_Score",
    "Total_V8_Candidate_Trace"
]

v8_1_required = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "Total_V8_1_Predicted",
    "V8_1_Decision",
    "OCR_Text"
]

for col in v8_required:
    if col not in v8.columns:
        raise ValueError(f"Missing V8 column: {col}")

for col in v8_1_required:
    if col not in v8_1.columns:
        raise ValueError(f"Missing V8.1 column: {col}")

# ------------------------------------------------------------
# 4. SELECT V8 DETAILS
# ------------------------------------------------------------

v8_details = v8[v8_required].copy()

v8_details = v8_details.rename(
    columns={
        "Total_Ground_Truth": "Ground_Truth",
        "Total_V8_Predicted": "V8_Prediction"
    }
)

# ------------------------------------------------------------
# 5. SELECT V8.1 DETAILS
# ------------------------------------------------------------

v8_1_details = v8_1[v8_1_required].copy()

v8_1_details = v8_1_details.rename(
    columns={
        "Total_Ground_Truth": "Ground_Truth_V8_1",
        "Total_V8_1_Predicted": "V8_1_Prediction"
    }
)

# ------------------------------------------------------------
# 6. MERGE SOURCE DATA
# ------------------------------------------------------------

print("\nMerging improved receipts with source data...")

details = receipt_ids.merge(
    v8_details,
    on="Receipt_ID",
    how="left",
    validate="one_to_one"
)

details = details.merge(
    v8_1_details,
    on="Receipt_ID",
    how="left",
    validate="one_to_one"
)

if details["OCR_Text"].isna().any():
    raise ValueError("OCR text missing for an improved receipt.")

if len(details) != len(receipt_ids):
    raise ValueError("Unexpected number of merged records.")

# ------------------------------------------------------------
# 7. CHECK GROUND TRUTH CONSISTENCY
# ------------------------------------------------------------

def normalize_amount(value):

    if pd.isna(value):
        return None

    try:
        return round(float(str(value).replace(",", "").strip()), 2)
    except (ValueError, TypeError):
        return str(value).strip()


for _, row in details.iterrows():

    gt_v8 = normalize_amount(row["Ground_Truth"])

    gt_v8_1 = normalize_amount(row["Ground_Truth_V8_1"])

    if gt_v8 != gt_v8_1:
        raise ValueError(
            f"Ground truth mismatch for {row['Receipt_ID']}"
        )

# ------------------------------------------------------------
# 8. DISPLAY DETAILED RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("DETAILED IMPROVEMENT ANALYSIS")
print("=" * 75)

for _, row in details.iterrows():

    print("\n" + "=" * 75)
    print("RECEIPT:", row["Receipt_ID"])
    print("=" * 75)

    print("\nGROUND TRUTH")
    print("-" * 55)
    print("Expected total:", row["Ground_Truth"])

    print("\nV8 RESULT")
    print("-" * 55)

    print("Prediction:", row["V8_Prediction"])
    print("Source:", row["Total_V8_Source"])
    print("Source line:", row["Total_V8_Source_Line"])
    print("Raw amount:", row["Total_V8_Raw_Amount"])
    print("Score:", row["Total_V8_Score"])

    print("\nV8 CANDIDATE TRACE")
    print("-" * 55)
    print(row["Total_V8_Candidate_Trace"])

    print("\nV8.1 RESULT")
    print("-" * 55)

    print("Prediction:", row["V8_1_Prediction"])
    print("Decision:", row["V8_1_Decision"])

    print("\nOCR TEXT")
    print("-" * 55)

    ocr_text = str(row["OCR_Text"])

    print(ocr_text if ocr_text.strip() else "[EMPTY OCR TEXT]")

# ------------------------------------------------------------
# 9. SAVE INVESTIGATION
# ------------------------------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "v8_1_improvement_investigation.csv"
)

details.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)

print("Receipts investigated:", len(details))
print("Saved:", output_path)

print("=" * 75)
