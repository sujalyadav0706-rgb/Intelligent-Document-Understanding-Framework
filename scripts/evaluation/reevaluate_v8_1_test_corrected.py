
import os
import re
import pandas as pd
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

# ============================================================
# CORRECTED V8.1 TEST EVALUATION
# Handles RM7.42, RM 7.42, $7.42 and ordinary numeric values
# ============================================================

INPUT_FILE = (
    r"Output\NLP_Entity_Extraction\V8_1_Test_Evaluation"
    r"\Evaluation\test_full_comparison_v8_1.csv"
)

OUTPUT_DIR = (
    r"Output\NLP_Entity_Extraction\V8_1_Test_Evaluation"
    r"\Corrected_Test_Evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. NORMALIZE AMOUNT VALUES
# ============================================================

def parse_amount(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    # Remove currency labels, whether or not a space follows.
    text = re.sub(r"(?i)(?:MYR|RM)\s*", "", text)

    # Remove common currency symbols.
    text = re.sub(r"[$€£]", "", text)

    # Remove thousands separators.
    text = text.replace(",", "")

    # Remove surrounding whitespace.
    text = text.strip()

    # Accept a signed number with up to two decimal places.
    if not re.fullmatch(r"[+-]?\d+(?:\.\d{1,2})?", text):
        return None

    try:
        amount = Decimal(text)

        return amount.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

    except InvalidOperation:
        return None


# ============================================================
# 2. LOAD TEST COMPARISON
# ============================================================

print("=" * 75)
print("CORRECTED V8.1 TEST EVALUATION")
print("=" * 75)

df = pd.read_csv(INPUT_FILE, dtype=str)

print(f"\nRecords loaded: {len(df)}")

required_columns = [
    "Receipt_ID",
    "Total_Ground_Truth",
    "V3_Fallback_Total",
    "V8_1_Predicted_Total",
    "V8_1_Decision"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# ============================================================
# 3. NORMALIZE GROUND TRUTH AND PREDICTIONS
# ============================================================

df["GT_Normalized"] = df["Total_Ground_Truth"].apply(parse_amount)

df["V3_Normalized"] = df["V3_Fallback_Total"].apply(parse_amount)

df["V8_1_Normalized"] = df["V8_1_Predicted_Total"].apply(parse_amount)


print("\nGROUND-TRUTH VALIDATION")
print("-" * 75)

total_records = len(df)

valid_gt = df["GT_Normalized"].notna().sum()
invalid_gt = total_records - valid_gt

currency_prefixed = df["Total_Ground_Truth"].fillna("").str.contains(
    r"(?i)(?:RM|MYR|\$|€|£)",
    regex=True
).sum()

print(f"Total receipts: {total_records}")
print(f"Valid numeric ground truth: {valid_gt}")
print(f"Invalid or missing ground truth: {invalid_gt}")
print(f"Currency-prefixed ground truths: {currency_prefixed}")


if invalid_gt > 0:

    invalid_records = df.loc[
        df["GT_Normalized"].isna(),
        ["Receipt_ID", "Total_Ground_Truth"]
    ]

    print("\nInvalid ground-truth records:")
    print(invalid_records.to_string(index=False))

    invalid_records.to_csv(
        os.path.join(OUTPUT_DIR, "invalid_ground_truth_records.csv"),
        index=False
    )

    raise ValueError(
        "Some ground-truth values could not be normalized."
    )


print("\nAll ground-truth amounts successfully normalized.")


# ============================================================
# 4. EXACT-MATCH EVALUATION
# ============================================================

df["V3_Correct"] = (
    df["V3_Normalized"].notna()
    & (df["V3_Normalized"] == df["GT_Normalized"])
)

df["V8_1_Correct"] = (
    df["V8_1_Normalized"].notna()
    & (df["V8_1_Normalized"] == df["GT_Normalized"])
)

df["V3_Missing"] = df["V3_Normalized"].isna()
df["V8_1_Missing"] = df["V8_1_Normalized"].isna()


def calculate_metrics(data, prediction_column, correct_column):

    total = len(data)
    correct = int(data[correct_column].sum())
    missing = int(data[prediction_column].isna().sum())
    incorrect = total - correct - missing

    accuracy = (correct / total * 100) if total else 0

    return {
        "Model": prediction_column,
        "Total_Receipts": total,
        "Correct_Predictions": correct,
        "Incorrect_Predictions": incorrect,
        "Missing_Predictions": missing,
        "Exact_Match_Accuracy_Percent": round(accuracy, 2)
    }


v3_metrics = calculate_metrics(
    df,
    "V3_Normalized",
    "V3_Correct"
)

v8_metrics = calculate_metrics(
    df,
    "V8_1_Normalized",
    "V8_1_Correct"
)

metrics_df = pd.DataFrame([v3_metrics, v8_metrics])


# ============================================================
# 5. TRANSITION ANALYSIS
# ============================================================

both_correct = int(
    (df["V3_Correct"] & df["V8_1_Correct"]).sum()
)

both_wrong = int(
    (~df["V3_Correct"] & ~df["V8_1_Correct"]).sum()
)

v3_only_correct = int(
    (df["V3_Correct"] & ~df["V8_1_Correct"]).sum()
)

v8_only_correct = int(
    (~df["V3_Correct"] & df["V8_1_Correct"]).sum()
)

transition_df = pd.DataFrame([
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

net_improvement = v8_only_correct - v3_only_correct


# ============================================================
# 6. DECISION-LEVEL PERFORMANCE
# ============================================================

decision_rows = []

for decision, group in df.groupby(
    "V8_1_Decision",
    dropna=False
):

    total = len(group)
    correct = int(group["V8_1_Correct"].sum())
    missing = int(group["V8_1_Missing"].sum())
    incorrect = total - correct - missing

    accuracy = (
        correct / total * 100
        if total else 0
    )

    decision_rows.append({
        "Decision": decision,
        "Total": total,
        "Correct": correct,
        "Incorrect": incorrect,
        "Missing": missing,
        "Exact_Match_Accuracy_Percent": round(accuracy, 2)
    })

decision_df = pd.DataFrame(decision_rows)


# ============================================================
# 7. ERROR, IMPROVEMENT AND REGRESSION FILES
# ============================================================

errors_df = df.loc[
    ~df["V8_1_Correct"]
].copy()

improvements_df = df.loc[
    (~df["V3_Correct"]) & (df["V8_1_Correct"])
].copy()

regressions_df = df.loc[
    (df["V3_Correct"]) & (~df["V8_1_Correct"])
].copy()


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_full_test_comparison.csv"
    ),
    index=False
)

metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_test_metrics.csv"
    ),
    index=False
)

transition_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_transition_summary.csv"
    ),
    index=False
)

decision_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_decision_performance.csv"
    ),
    index=False
)

errors_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_v8_1_errors.csv"
    ),
    index=False
)

improvements_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_v8_1_improvements.csv"
    ),
    index=False
)

regressions_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "corrected_v8_1_regressions.csv"
    ),
    index=False
)


# ============================================================
# 9. GENERATE FINAL REPORT
# ============================================================

report = []

report.append("=" * 75)
report.append("CORRECTED V8.1 INDEPENDENT TEST EVALUATION REPORT")
report.append("=" * 75)

report.append("")
report.append("DATASET")
report.append("-" * 75)
report.append(f"Total test receipts: {total_records}")
report.append(f"Valid ground-truth receipts: {valid_gt}")
report.append(f"Invalid ground-truth receipts: {invalid_gt}")
report.append(f"Currency-prefixed ground truths: {currency_prefixed}")

report.append("")
report.append("EXACT-MATCH PERFORMANCE")
report.append("-" * 75)

for _, row in metrics_df.iterrows():

    report.append(f"\n{row['Model']}")
    report.append(f"Correct: {row['Correct_Predictions']}")
    report.append(f"Incorrect: {row['Incorrect_Predictions']}")
    report.append(f"Missing: {row['Missing_Predictions']}")
    report.append(
        "Exact-match accuracy: "
        f"{row['Exact_Match_Accuracy_Percent']:.2f}%"
    )

report.append("")
report.append("TRANSITION ANALYSIS")
report.append("-" * 75)

report.append(f"Correct in both: {both_correct}")
report.append(f"Incorrect in both: {both_wrong}")
report.append(f"V3 only correct: {v3_only_correct}")
report.append(f"V8.1 only correct: {v8_only_correct}")
report.append(f"Net improvement: {net_improvement}")

report.append("")
report.append("V8.1 DECISION-LEVEL PERFORMANCE")
report.append("-" * 75)

for _, row in decision_df.iterrows():

    report.append(
        f"{row['Decision']}: "
        f"Total={row['Total']}, "
        f"Correct={row['Correct']}, "
        f"Incorrect={row['Incorrect']}, "
        f"Missing={row['Missing']}, "
        f"Accuracy={row['Exact_Match_Accuracy_Percent']:.2f}%"
    )

report.append("")
report.append("ERROR ANALYSIS")
report.append("-" * 75)
report.append(f"V8.1 errors: {len(errors_df)}")
report.append(f"V8.1 improvements over V3: {len(improvements_df)}")
report.append(f"V8.1 regressions against V3: {len(regressions_df)}")

report.append("")
report.append("EVALUATION NOTE")
report.append("-" * 75)
report.append(
    "Performance is reported using exact-match accuracy for total "
    "amount extraction. A prediction is correct only when its "
    "normalized two-decimal amount equals the normalized ground truth."
)
report.append(
    "Missing predictions are counted separately from incorrect "
    "non-empty predictions."
)
report.append(
    "This is a single-field extraction evaluation, not a conventional "
    "binary classification precision/recall/F1 evaluation."
)

report_text = "\n".join(report)

report_path = os.path.join(
    OUTPUT_DIR,
    "corrected_v8_1_test_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report_text)


# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("CORRECTED TEST EVALUATION RESULTS")
print("=" * 75)

print("\nEXACT-MATCH METRICS")
print(metrics_df.to_string(index=False))

print("\nTRANSITION SUMMARY")
print(transition_df.to_string(index=False))

print("\nDECISION-LEVEL PERFORMANCE")
print(decision_df.to_string(index=False))

print("\nERROR ANALYSIS")
print(f"V8.1 errors: {len(errors_df)}")
print(f"V8.1 improvements: {len(improvements_df)}")
print(f"V8.1 regressions: {len(regressions_df)}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nREPORT:")
print(report_path)

print("\n" + "=" * 75)
print("CORRECTED EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 75)
