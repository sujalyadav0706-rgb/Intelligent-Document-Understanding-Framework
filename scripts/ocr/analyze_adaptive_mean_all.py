
import os
import pandas as pd

# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "adaptive_mean_all_receipts_results.csv"
)

OUTPUT_FOLDER = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "Error_Analysis"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 65)
print("ADAPTIVE MEAN ERROR ANALYSIS")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully!")
print("Total receipts:", len(df))

print("\nAvailable columns:")
for column in df.columns:
    print("-", column)


# ============================================================
# 3. IDENTIFY REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Receipt_ID",
    "Baseline_Default_WER",
    "PSM6_WER",
    "Adaptive_Mean_WER",
    "WER_Improvement"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

id_col = "Receipt_ID"
default_col = "Baseline_Default_WER"
psm6_col = "PSM6_WER"
adaptive_col = "Adaptive_Mean_WER"
improvement_col = "WER_Improvement"


# ============================================================
# 4. CLEAN AND VALIDATE DATA
# ============================================================

numeric_columns = [
    default_col,
    psm6_col,
    adaptive_col,
    improvement_col
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.dropna(subset=numeric_columns).copy()

print("\nValid receipts:", len(df))

# Positive = Adaptive Mean improved
# Negative = Adaptive Mean worsened
# Zero = unchanged

df["Adaptive_WER_Improvement"] = df[improvement_col]

df["Adaptive_Result"] = df[
    "Adaptive_WER_Improvement"
].apply(
    lambda value:
        "Improved" if value > 0
        else "Worsened" if value < 0
        else "Unchanged"
)


# ============================================================
# 5. TOP 20 HIGHEST PSM6 WER
# ============================================================

print("\nPreparing 20 highest PSM6 WER receipts...")

worst_20 = df.sort_values(
    by=psm6_col,
    ascending=False
).head(20)

worst_20.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "top_20_highest_psm6_wer.csv"
    ),
    index=False
)


# ============================================================
# 6. TOP 20 LOWEST PSM6 WER
# ============================================================

print("Preparing 20 lowest PSM6 WER receipts...")

best_20 = df.sort_values(
    by=psm6_col,
    ascending=True
).head(20)

best_20.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "top_20_lowest_psm6_wer.csv"
    ),
    index=False
)


# ============================================================
# 7. TOP 20 MOST IMPROVED RECEIPTS
# ============================================================

print("Preparing 20 most improved receipts...")

most_improved = df.sort_values(
    by="Adaptive_WER_Improvement",
    ascending=False
).head(20)

most_improved.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "top_20_adaptive_improvements.csv"
    ),
    index=False
)


# ============================================================
# 8. TOP 20 MOST WORSENED RECEIPTS
# ============================================================

print("Preparing 20 most worsened receipts...")

most_worsened = df.sort_values(
    by="Adaptive_WER_Improvement",
    ascending=True
).head(20)

most_worsened.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "top_20_adaptive_deteriorations.csv"
    ),
    index=False
)


# ============================================================
# 9. CALCULATE SUMMARY STATISTICS
# ============================================================

total = len(df)

improved = (
    df["Adaptive_WER_Improvement"] > 0
).sum()

worsened = (
    df["Adaptive_WER_Improvement"] < 0
).sum()

unchanged = (
    df["Adaptive_WER_Improvement"] == 0
).sum()

average_default = df[default_col].mean()
average_psm6 = df[psm6_col].mean()
average_adaptive = df[adaptive_col].mean()

average_improvement = (
    df["Adaptive_WER_Improvement"].mean()
)

summary = f"""
=================================================================
ADAPTIVE MEAN ERROR ANALYSIS SUMMARY
=================================================================

DATASET INFORMATION
-----------------------------------------------------------------
Total receipts analysed: {total}

AVERAGE WORD ERROR RATE
-----------------------------------------------------------------
Baseline Default Grayscale WER: {average_default:.2f}%
Grayscale PSM6 WER:             {average_psm6:.2f}%
Adaptive Mean PSM6 WER:         {average_adaptive:.2f}%

ADAPTIVE MEAN COMPARISON WITH PSM6
-----------------------------------------------------------------
Average WER improvement: {average_improvement:.2f} percentage points

Improved receipts:  {improved}
Worsened receipts:  {worsened}
Unchanged receipts: {unchanged}

PERCENTAGE DISTRIBUTION
-----------------------------------------------------------------
Improved:  {improved / total * 100:.2f}%
Worsened:  {worsened / total * 100:.2f}%
Unchanged: {unchanged / total * 100:.2f}%

PSM6 WER DISTRIBUTION
-----------------------------------------------------------------
Minimum WER: {df[psm6_col].min():.2f}%
Maximum WER: {df[psm6_col].max():.2f}%
Median WER:  {df[psm6_col].median():.2f}%

ADAPTIVE MEAN WER DISTRIBUTION
-----------------------------------------------------------------
Minimum WER: {df[adaptive_col].min():.2f}%
Maximum WER: {df[adaptive_col].max():.2f}%
Median WER:  {df[adaptive_col].median():.2f}%

IMPROVEMENT DISTRIBUTION
-----------------------------------------------------------------
Largest improvement: {df['Adaptive_WER_Improvement'].max():.2f}
Largest deterioration: {df['Adaptive_WER_Improvement'].min():.2f}

=================================================================
INTERPRETATION
=================================================================

Positive WER improvement means Adaptive Mean performed better
than Grayscale PSM6.

Negative WER improvement means Adaptive Mean performed worse
than Grayscale PSM6.

Zero means both methods produced the same WER.

=================================================================
"""

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "adaptive_mean_error_analysis_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)


# ============================================================
# 10. DISPLAY RESULTS IN TERMINAL
# ============================================================

display_columns = [
    id_col,
    psm6_col,
    adaptive_col,
    "Adaptive_WER_Improvement"
]

print("\n" + "=" * 65)
print("TOP 10 MOST IMPROVED RECEIPTS")
print("=" * 65)

print(
    most_improved[display_columns]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("TOP 10 MOST WORSENED RECEIPTS")
print("=" * 65)

print(
    most_worsened[display_columns]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("TOP 10 HIGHEST PSM6 WER")
print("=" * 65)

print(
    worst_20[display_columns]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 11. SAVE FINAL SUMMARY
# ============================================================

print(summary)

print("\n" + "=" * 65)
print("ERROR ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nOutput folder:")
print(OUTPUT_FOLDER)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_FOLDER):
    print("-", filename)

print("\nAll results saved successfully!")
