
import os
import pandas as pd

print("=" * 75)
print("DIRECT COMPARISON: V8 vs V8.1")
print("=" * 75)

# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------

V8_PATH = (
    r"Output\NLP_Entity_Extraction"
    r"\Rule_Based_Baseline_V8"
    r"\training_total_comparison_v8.csv"
)

V8_1_PATH = (
    r"Output\NLP_Entity_Extraction"
    r"\Rule_Based_Baseline_V8_1"
    r"\training_total_comparison_v8_1.csv"
)

OUTPUT_DIR = (
    r"Output\NLP_Entity_Extraction"
    r"\V8_vs_V8_1_Comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\nLoading V8...")
v8 = pd.read_csv(V8_PATH)
print("V8 records:", len(v8))

print("\nLoading V8.1...")
v8_1 = pd.read_csv(V8_1_PATH)
print("V8.1 records:", len(v8_1))

# ------------------------------------------------------------
# 3. SELECT REQUIRED COLUMNS
# ------------------------------------------------------------

required_v8 = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "Total_V8_Predicted"
]

required_v8_1 = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "Total_V8_1_Predicted",
    "V8_1_Decision"
]

for col in required_v8:
    if col not in v8.columns:
        raise ValueError(f"Missing V8 column: {col}")

for col in required_v8_1:
    if col not in v8_1.columns:
        raise ValueError(f"Missing V8.1 column: {col}")

v8_data = v8[required_v8].copy()

v8_data = v8_data.rename(
    columns={
        "Total_Ground_Truth": "Ground_Truth_V8",
        "Total_V8_Predicted": "V8_Prediction"
    }
)

v8_1_data = v8_1[required_v8_1].copy()

v8_1_data = v8_1_data.rename(
    columns={
        "Total_Ground_Truth": "Ground_Truth_V8_1",
        "Total_V8_1_Predicted": "V8_1_Prediction"
    }
)

v8_data["V8_Decision"] = "V8 candidate ranking"

v8_1_data = v8_1_data.rename(
    columns={"V8_1_Decision": "V8_1_Decision"}
)

# ------------------------------------------------------------
# 4. CHECK DUPLICATES
# ------------------------------------------------------------

if v8_data["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate Receipt_ID in V8.")

if v8_1_data["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate Receipt_ID in V8.1.")

# ------------------------------------------------------------
# 5. MERGE
# ------------------------------------------------------------

print("\nMerging datasets...")

data = pd.merge(
    v8_data,
    v8_1_data,
    on="Receipt_ID",
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("\nMERGE STATUS")
print(data["_merge"].value_counts().to_string())

if not (data["_merge"] == "both").all():
    raise ValueError("Receipt ID mismatch detected.")

# ------------------------------------------------------------
# 6. NORMALIZE AMOUNTS
# ------------------------------------------------------------

def normalize_amount(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.lower() in ("", "nan", "none", "null"):
        return None

    try:
        number = float(text.replace(",", ""))
        return f"{number:.2f}"

    except (ValueError, TypeError):
        return text.upper()


for column in [
    "Ground_Truth_V8",
    "Ground_Truth_V8_1",
    "V8_Prediction",
    "V8_1_Prediction"
]:

    data[column + "_Normalized"] = data[column].apply(
        normalize_amount
    )

# ------------------------------------------------------------
# 7. VALIDATE GROUND TRUTH
# ------------------------------------------------------------

def is_missing(value):
    return pd.isna(value)


data["GT_V8"] = data[
    "Ground_Truth_V8_Normalized"
]

data["GT_V8_1"] = data[
    "Ground_Truth_V8_1_Normalized"
]

both_missing = (
    data["GT_V8"].isna()
    & data["GT_V8_1"].isna()
)

one_missing = (
    data["GT_V8"].isna()
    != data["GT_V8_1"].isna()
)

both_present = (
    data["GT_V8"].notna()
    & data["GT_V8_1"].notna()
)

different_values = (
    both_present
    & (data["GT_V8"] != data["GT_V8_1"])
)

if one_missing.any() or different_values.any():

    print("\nGROUND-TRUTH MISMATCHES:")

    print(
        data.loc[
            one_missing | different_values,
            [
                "Receipt_ID",
                "Ground_Truth_V8",
                "Ground_Truth_V8_1"
            ]
        ].to_string(index=False)
    )

    raise ValueError(
        "Ground-truth mismatch detected. "
        "Resolve before evaluation."
    )

print("\nGROUND-TRUTH VALIDATION")
print("-" * 60)
print("Total receipts:", len(data))
print("Both ground truths missing:", int(both_missing.sum()))
print("Valid matching ground truths:", int(both_present.sum()))
print("Ground-truth mismatches:", 0)

# ------------------------------------------------------------
# 8. KEEP VALID GROUND-TRUTH RECORDS
# ------------------------------------------------------------

valid = data.loc[both_present].copy()

valid["Ground_Truth"] = valid["GT_V8"]

# ------------------------------------------------------------
# 9. CALCULATE CORRECTNESS
# ------------------------------------------------------------

valid["V8_Correct"] = (
    valid["V8_Prediction_Normalized"]
    == valid["Ground_Truth"]
)

valid["V8_1_Correct"] = (
    valid["V8_1_Prediction_Normalized"]
    == valid["Ground_Truth"]
)

# Missing predictions are incorrect.
valid["V8_Correct"] = valid["V8_Correct"].fillna(False)
valid["V8_1_Correct"] = valid["V8_1_Correct"].fillna(False)

# ------------------------------------------------------------
# 10. TRANSITION CLASSIFICATION
# ------------------------------------------------------------

def classify_transition(row):

    if row["V8_Correct"] and row["V8_1_Correct"]:
        return "Correct in both"

    if not row["V8_Correct"] and not row["V8_1_Correct"]:
        return "Incorrect in both"

    if row["V8_Correct"] and not row["V8_1_Correct"]:
        return "V8 only correct"

    return "V8.1 only correct"


valid["Transition"] = valid.apply(
    classify_transition,
    axis=1
)

# ------------------------------------------------------------
# 11. TRANSITION COUNTS
# ------------------------------------------------------------

order = [
    "Correct in both",
    "Incorrect in both",
    "V8 only correct",
    "V8.1 only correct"
]

counts = (
    valid["Transition"]
    .value_counts()
    .reindex(order, fill_value=0)
)

print("\n" + "=" * 75)
print("V8 vs V8.1 TRANSITION ANALYSIS")
print("=" * 75)

for name, count in counts.items():
    print(f"{name:<25}: {count}")

# ------------------------------------------------------------
# 12. ACCURACY COMPARISON
# ------------------------------------------------------------

total = len(valid)

v8_correct = int(valid["V8_Correct"].sum())
v8_1_correct = int(valid["V8_1_Correct"].sum())

v8_accuracy = v8_correct / total * 100
v8_1_accuracy = v8_1_correct / total * 100

net_gain = v8_1_correct - v8_correct

print("\n" + "=" * 75)
print("EXACT-MATCH ACCURACY")
print("=" * 75)

print(f"Valid ground truth : {total}")
print(f"V8 exact matches   : {v8_correct}")
print(f"V8 accuracy        : {v8_accuracy:.2f}%")

print()

print(f"V8.1 exact matches : {v8_1_correct}")
print(f"V8.1 accuracy      : {v8_1_accuracy:.2f}%")

print()

print(f"Net additional matches: {net_gain:+d}")
print(
    "Accuracy improvement : "
    f"{v8_1_accuracy - v8_accuracy:+.2f} percentage points"
)

# ------------------------------------------------------------
# 13. SAVE TRANSITION SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame({
    "Transition": counts.index,
    "Count": counts.values
})

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v8_v8_1_transition_summary.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 14. SAVE ALL VALID COMPARISONS
# ------------------------------------------------------------

valid.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v8_v8_1_full_comparison.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 15. SAVE CHANGED RECEIPTS
# ------------------------------------------------------------

changed = valid.loc[
    valid["V8_Correct"] != valid["V8_1_Correct"]
].copy()

changed_columns = [
    "Receipt_ID",
    "Ground_Truth",
    "V8_Prediction",
    "V8_1_Prediction",
    "V8_Decision",
    "V8_1_Decision",
    "V8_Correct",
    "V8_1_Correct",
    "Transition"
]

changed[changed_columns].to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v8_v8_1_changed_receipts.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 16. SAVE IMPROVEMENTS
# ------------------------------------------------------------

improved = valid.loc[
    valid["Transition"] == "V8.1 only correct"
]

improved[changed_columns].to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v8_1_improved_receipts.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 17. SAVE REGRESSIONS
# ------------------------------------------------------------

regressions = valid.loc[
    valid["Transition"] == "V8 only correct"
]

regressions[changed_columns].to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v8_1_regression_receipts.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 18. SAVE TEXT REPORT
# ------------------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "v8_vs_v8_1_report.txt"
)

with open(report_path, "w", encoding="utf-8") as report:

    report.write("V8 vs V8.1 DIRECT COMPARISON\n")
    report.write("=" * 60 + "\n\n")

    report.write(f"Valid receipts: {total}\n")
    report.write(f"V8 exact matches: {v8_correct}\n")
    report.write(f"V8 accuracy: {v8_accuracy:.2f}%\n")
    report.write(f"V8.1 exact matches: {v8_1_correct}\n")
    report.write(f"V8.1 accuracy: {v8_1_accuracy:.2f}%\n")
    report.write(f"Net additional matches: {net_gain:+d}\n")
    report.write(
        f"Accuracy improvement: "
        f"{v8_1_accuracy - v8_accuracy:+.2f} pp\n\n"
    )

    report.write("TRANSITIONS\n")
    report.write("-" * 40 + "\n")

    for name, count in counts.items():
        report.write(f"{name}: {count}\n")

print("\n" + "=" * 75)
print("COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 75)

print("Valid receipts evaluated:", total)
print("Changed receipts:", len(changed))
print("Output folder:", OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

print("=" * 75)
