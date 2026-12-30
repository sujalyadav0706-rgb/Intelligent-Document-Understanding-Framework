
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path(
    "Output/NLP_Entity_Extraction/Rule_Based_Baseline_V1"
)

comparison = pd.read_csv(
    OUTPUT_DIR / "training_entity_comparison_v1.csv"
)

errors = pd.read_csv(
    OUTPUT_DIR / "entity_extraction_errors_v1.csv"
)

print("=" * 80)
print("RULE-BASED NLP V1 - ERROR ANALYSIS")
print("=" * 80)

# ------------------------------------------------------------
# 1. Error counts by entity
# ------------------------------------------------------------

print("\n1. ERRORS BY ENTITY")
print("-" * 60)

print(errors["Entity"].value_counts().to_string())

# ------------------------------------------------------------
# 2. Missing vs incorrect predictions
# ------------------------------------------------------------

print("\n2. MISSING VS INCORRECT PREDICTIONS")
print("-" * 60)

for entity in ["Company", "Address", "Date", "Total"]:

    subset = errors[errors["Entity"] == entity]

    missing = subset["Prediction"].isna().sum()
    incorrect = len(subset) - missing

    print(f"\n{entity}")
    print("Missing predictions:", missing)
    print("Incorrect non-empty predictions:", incorrect)

# ------------------------------------------------------------
# 3. Inspect company errors
# ------------------------------------------------------------

print("\n\n3. COMPANY EXTRACTION ERRORS")
print("=" * 80)

company_errors = errors[errors["Entity"] == "Company"]

for _, row in company_errors.head(10).iterrows():

    print("\nReceipt:", row["Receipt_ID"])
    print("Ground truth:", row["Ground_Truth"])
    print("Prediction:", row["Prediction"])
    print("OCR beginning:")
    print(str(row["OCR_Text"])[:700])
    print("-" * 60)

# ------------------------------------------------------------
# 4. Inspect address errors
# ------------------------------------------------------------

print("\n\n4. ADDRESS EXTRACTION ERRORS")
print("=" * 80)

address_errors = errors[errors["Entity"] == "Address"]

for _, row in address_errors.head(10).iterrows():

    print("\nReceipt:", row["Receipt_ID"])
    print("Ground truth:", row["Ground_Truth"])
    print("Prediction:", row["Prediction"])
    print("OCR beginning:")
    print(str(row["OCR_Text"])[:1000])
    print("-" * 60)

# ------------------------------------------------------------
# 5. Inspect date errors
# ------------------------------------------------------------

print("\n\n5. DATE EXTRACTION ERRORS")
print("=" * 80)

date_errors = errors[errors["Entity"] == "Date"]

for _, row in date_errors.head(10).iterrows():

    print("\nReceipt:", row["Receipt_ID"])
    print("Ground truth:", row["Ground_Truth"])
    print("Prediction:", row["Prediction"])
    print("OCR text:")
    print(str(row["OCR_Text"])[:800])
    print("-" * 60)

# ------------------------------------------------------------
# 6. Inspect total errors
# ------------------------------------------------------------

print("\n\n6. TOTAL EXTRACTION ERRORS")
print("=" * 80)

total_errors = errors[errors["Entity"] == "Total"]

for _, row in total_errors.head(15).iterrows():

    print("\nReceipt:", row["Receipt_ID"])
    print("Ground truth:", row["Ground_Truth"])
    print("Prediction:", row["Prediction"])
    print("OCR text:")
    print(str(row["OCR_Text"])[:1200])
    print("-" * 60)

# ------------------------------------------------------------
# 7. Summary
# ------------------------------------------------------------

print("\n\n7. ERROR ANALYSIS SUMMARY")
print("=" * 80)

for entity in ["Company", "Address", "Date", "Total"]:

    subset = errors[errors["Entity"] == entity]

    print(f"{entity}: {len(subset)} errors")

print("\nERROR ANALYSIS COMPLETED")
