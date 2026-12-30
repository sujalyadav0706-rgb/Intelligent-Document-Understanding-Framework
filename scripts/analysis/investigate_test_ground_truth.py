
import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation",
    "Evaluation",
    "test_full_comparison_v8_1.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation",
    "Ground_Truth_Investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 75)
print("TEST GROUND-TRUTH INVESTIGATION")
print("=" * 75)

df = pd.read_csv(FILE)

print("\nTotal records:", len(df))
print("\nColumns:")
print(df.columns.tolist())

column = "Total_Ground_Truth"

if column not in df.columns:
    raise KeyError(
        f"{column} not found. Available columns: {df.columns.tolist()}"
    )

raw = df[column]

numeric = pd.to_numeric(
    raw,
    errors="coerce"
)

missing = raw.isna()

non_numeric = (
    raw.notna()
    & numeric.isna()
)

valid = numeric.notna()

print("\nGROUND-TRUTH SUMMARY")
print("-" * 75)

print("Total records:", len(df))
print("Valid numeric totals:", int(valid.sum()))
print("Missing totals:", int(missing.sum()))
print("Non-numeric totals:", int(non_numeric.sum()))

print("\nRaw value types:")
print(raw.map(lambda x: type(x).__name__).value_counts().to_string())

print("\nNon-numeric raw values:")
print(
    df.loc[
        non_numeric,
        ["Receipt_ID", column]
    ].to_string(index=False)
)

print("\nMissing ground-truth records:")
print(
    df.loc[
        missing,
        [
            "Receipt_ID",
            column,
            "V3_Fallback_Total",
            "V8_1_Predicted_Total",
            "V8_1_Decision"
        ]
    ].to_string(index=False)
)

# Save all records for review.
missing_df = df.loc[missing].copy()

missing_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "missing_ground_truth_records.csv"
    ),
    index=False
)

non_numeric_df = df.loc[non_numeric].copy()

non_numeric_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "non_numeric_ground_truth_records.csv"
    ),
    index=False
)

# Check prediction values for records with missing GT.
print("\nPREDICTIONS IN MISSING-GT RECORDS")
print("-" * 75)

if len(missing_df):

    print(
        "V8.1 prediction available:",
        int(
            pd.to_numeric(
                missing_df["V8_1_Predicted_Total"],
                errors="coerce"
            ).notna().sum()
        )
    )

    print(
        "V3 prediction available:",
        int(
            pd.to_numeric(
                missing_df["V3_Fallback_Total"],
                errors="coerce"
            ).notna().sum()
        )
    )

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nInvestigation completed.")
