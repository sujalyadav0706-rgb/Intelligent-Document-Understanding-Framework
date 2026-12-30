
import os
import pandas as pd

print("=" * 70)
print("V8 vs V8.1 GROUND-TRUTH INVESTIGATION")
print("=" * 70)

V8_PATH = r"Output\NLP_Entity_Extraction\Rule_Based_Baseline_V8\training_total_comparison_v8.csv"
V8_1_PATH = r"Output\NLP_Entity_Extraction\Rule_Based_Baseline_V8_1\training_total_comparison_v8_1.csv"

OUTPUT_DIR = r"Output\NLP_Entity_Extraction\V8_vs_V8_1_Comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load files
print("\nLoading V8...")
v8 = pd.read_csv(V8_PATH)

print("V8 records:", len(v8))

print("\nLoading V8.1...")
v8_1 = pd.read_csv(V8_1_PATH)

print("V8.1 records:", len(v8_1))

# 2. Select ground-truth columns
v8_gt = v8[["Receipt_ID", "Total_Ground_Truth"]].copy()
v8_gt = v8_gt.rename(
    columns={"Total_Ground_Truth": "V8_Ground_Truth"}
)

v8_1_gt = v8_1[["Receipt_ID", "Total_Ground_Truth"]].copy()
v8_1_gt = v8_1_gt.rename(
    columns={"Total_Ground_Truth": "V8_1_Ground_Truth"}
)

# 3. Merge
merged = pd.merge(
    v8_gt,
    v8_1_gt,
    on="Receipt_ID",
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("\nMERGE STATUS")
print(merged["_merge"].value_counts().to_string())

if not (merged["_merge"] == "both").all():
    raise ValueError("Receipt IDs do not match.")

# 4. Normalize monetary values
def normalize_amount(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.lower() in ("", "nan", "none", "null"):
        return None

    try:
        return round(float(text.replace(",", "")), 2)
    except (ValueError, TypeError):
        return text.upper()


merged["V8_Normalized"] = merged["V8_Ground_Truth"].apply(
    normalize_amount
)

merged["V8_1_Normalized"] = merged["V8_1_Ground_Truth"].apply(
    normalize_amount
)

# 5. Classify differences
def classify_difference(row):

    a = row["V8_Normalized"]
    b = row["V8_1_Normalized"]

    if a is None and b is None:
        return "Both Missing"

    if a is None:
        return "Missing in V8"

    if b is None:
        return "Missing in V8.1"

    if a != b:
        return "Numerical Difference"

    if str(row["V8_Ground_Truth"]).strip() != str(
        row["V8_1_Ground_Truth"]
    ).strip():
        return "Formatting Difference"

    return "Exact Match"


merged["Difference_Type"] = merged.apply(
    classify_difference,
    axis=1
)

# 6. Print summary
print("\n" + "=" * 70)
print("GROUND-TRUTH COMPARISON SUMMARY")
print("=" * 70)

print(
    merged["Difference_Type"]
    .value_counts()
    .to_string()
)

# 7. Actual mismatches
mismatches = merged[
    merged["Difference_Type"].isin(
        ["Missing in V8", "Missing in V8.1", "Numerical Difference"]
    )
].copy()

print("\n" + "=" * 70)
print("ACTUAL GROUND-TRUTH MISMATCHES")
print("=" * 70)

print("Mismatch records:", len(mismatches))

if len(mismatches) > 0:

    print(
        mismatches[
            [
                "Receipt_ID",
                "V8_Ground_Truth",
                "V8_1_Ground_Truth",
                "V8_Normalized",
                "V8_1_Normalized",
                "Difference_Type"
            ]
        ].to_string(index=False)
    )

# 8. Formatting-only differences
formatting = merged[
    merged["Difference_Type"] == "Formatting Difference"
]

print("\nFORMATTING-ONLY DIFFERENCES:", len(formatting))

if len(formatting) > 0:

    print(
        formatting[
            [
                "Receipt_ID",
                "V8_Ground_Truth",
                "V8_1_Ground_Truth"
            ]
        ].to_string(index=False)
    )

# 9. Save results
all_path = os.path.join(
    OUTPUT_DIR,
    "ground_truth_comparison_all.csv"
)

mismatch_path = os.path.join(
    OUTPUT_DIR,
    "ground_truth_actual_mismatches.csv"
)

merged.to_csv(all_path, index=False)
mismatches.to_csv(mismatch_path, index=False)

# 10. Final summary
print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("=" * 70)

print("Total receipts:", len(merged))
print(
    "Exact matches:",
    (merged["Difference_Type"] == "Exact Match").sum()
)
print("Formatting differences:", len(formatting))
print("Both missing:", (merged["Difference_Type"] == "Both Missing").sum())
print("Actual mismatches:", len(mismatches))

print("\nOutput files:")
print(all_path)
print(mismatch_path)

print("=" * 70)
