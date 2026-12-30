
import os
import pandas as pd

print("=" * 75)
print("UNIFIED OCR METHOD COMPARISON")
print("=" * 75)

# =========================================================
# 1. FILE PATHS
# =========================================================

mean_file = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "adaptive_mean_all_receipts_results.csv"
)

gaussian_file = (
    "Output/PSM6_All/Adaptive_Gaussian_All/"
    "adaptive_gaussian_all_receipts_results.csv"
)

otsu_file = (
    "Output/PSM6_All/Otsu_All/"
    "otsu_all_receipts_results.csv"
)

output_folder = (
    "Output/PSM6_All/Unified_Comparison"
)

os.makedirs(output_folder, exist_ok=True)

# =========================================================
# 2. LOAD CSV FILES
# =========================================================

print("\nLoading experiment results...")

mean_df = pd.read_csv(mean_file)
gaussian_df = pd.read_csv(gaussian_file)
otsu_df = pd.read_csv(otsu_file)

print("All experiment files loaded successfully!")

# =========================================================
# 3. SELECT REQUIRED COLUMNS
# =========================================================

mean_df = mean_df[
    ["Receipt_ID", "PSM6_WER", "Adaptive_Mean_WER"]
].drop_duplicates("Receipt_ID")

gaussian_df = gaussian_df[
    ["Receipt_ID", "PSM6_WER", "Adaptive_Gaussian_WER"]
].drop_duplicates("Receipt_ID")

otsu_df = otsu_df[
    ["Receipt_ID", "PSM6_WER", "Otsu_WER"]
].drop_duplicates("Receipt_ID")

# =========================================================
# 4. MATCH COMMON RECEIPTS
# =========================================================

comparison = pd.merge(
    mean_df,
    gaussian_df,
    on="Receipt_ID",
    how="inner",
    suffixes=("_Mean", "_Gaussian")
)

comparison = pd.merge(
    comparison,
    otsu_df,
    on="Receipt_ID",
    how="inner"
)

print("\nReceipt counts:")
print("Adaptive Mean:", len(mean_df))
print("Adaptive Gaussian:", len(gaussian_df))
print("Otsu:", len(otsu_df))
print("Common receipts:", len(comparison))

if comparison.empty:
    raise ValueError("No common receipt IDs were found.")

# =========================================================
# 5. VERIFY PSM6 BASELINES
# =========================================================

baseline_columns = [
    "PSM6_WER_Mean",
    "PSM6_WER_Gaussian",
    "PSM6_WER"
]

comparison["PSM6_Baseline_Difference"] = (
    comparison[baseline_columns].max(axis=1)
    - comparison[baseline_columns].min(axis=1)
)

mismatch_count = (
    comparison["PSM6_Baseline_Difference"] > 0.011
).sum()

print("\nPSM6 baseline mismatches:", mismatch_count)

if mismatch_count > 0:
    raise ValueError(
        "PSM6 baselines differ between experiment files. "
        "Investigate before accepting this comparison."
    )

# =========================================================
# 6. CREATE COMMON BASELINE
# =========================================================

comparison["Grayscale_PSM6_WER"] = comparison[
    baseline_columns
].mean(axis=1)

# =========================================================
# 7. CALCULATE IMPROVEMENTS
# =========================================================

comparison["Mean_Improvement"] = (
    comparison["Grayscale_PSM6_WER"]
    - comparison["Adaptive_Mean_WER"]
)

comparison["Gaussian_Improvement"] = (
    comparison["Grayscale_PSM6_WER"]
    - comparison["Adaptive_Gaussian_WER"]
)

comparison["Otsu_Improvement"] = (
    comparison["Grayscale_PSM6_WER"]
    - comparison["Otsu_WER"]
)

# =========================================================
# 8. IDENTIFY BEST METHOD PER RECEIPT
# =========================================================

def get_best_method(row):

    methods = {
        "Grayscale PSM6": row["Grayscale_PSM6_WER"],
        "Adaptive Mean": row["Adaptive_Mean_WER"],
        "Adaptive Gaussian": row["Adaptive_Gaussian_WER"],
        "Otsu": row["Otsu_WER"]
    }

    minimum = min(methods.values())

    # Return all tied best methods rather than
    # arbitrarily selecting the first one.
    winners = [
        name
        for name, value in methods.items()
        if abs(value - minimum) < 0.000001
    ]

    return " / ".join(winners)


comparison["Best_Method"] = comparison.apply(
    get_best_method,
    axis=1
)

# =========================================================
# 9. CALCULATE SUMMARY
# =========================================================

methods = {
    "Grayscale PSM6": "Grayscale_PSM6_WER",
    "Adaptive Mean": "Adaptive_Mean_WER",
    "Adaptive Gaussian": "Adaptive_Gaussian_WER",
    "Otsu": "Otsu_WER"
}

baseline_average = comparison[
    "Grayscale_PSM6_WER"
].mean()

summary = []

for method, column in methods.items():

    average = comparison[column].mean()

    median = comparison[column].median()

    improvement = baseline_average - average

    if method == "Grayscale PSM6":

        improved = 0
        worsened = 0
        unchanged = len(comparison)

    else:

        difference = (
            comparison["Grayscale_PSM6_WER"]
            - comparison[column]
        )

        improved = int((difference > 0).sum())

        worsened = int((difference < 0).sum())

        unchanged = int((difference == 0).sum())

    best_count = int(
        comparison["Best_Method"].apply(
            lambda value: method in value.split(" / ")
        ).sum()
    )

    summary.append({

        "Method": method,

        "Average_WER": average,

        "Median_WER": median,

        "Improvement_vs_PSM6": improvement,

        "Improved_Receipts": improved,

        "Worsened_Receipts": worsened,

        "Unchanged_Receipts": unchanged,

        "Best_Method_Receipts": best_count

    })

summary_df = pd.DataFrame(summary)

# =========================================================
# 10. PRINT SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("UNIFIED OCR PERFORMANCE RESULTS")
print("=" * 75)

print(
    summary_df.to_string(
        index=False,
        formatters={
            "Average_WER": "{:.2f}%".format,
            "Median_WER": "{:.2f}%".format,
            "Improvement_vs_PSM6": "{:+.2f} pp".format
        }
    )
)

# =========================================================
# 11. BEST METHOD COUNTS
# =========================================================

print("\n" + "=" * 75)
print("BEST METHOD PER RECEIPT")
print("=" * 75)

best_counts = comparison["Best_Method"].value_counts()

for method, count in best_counts.items():

    percentage = count / len(comparison) * 100

    print(
        f"{method}: {count} receipts ({percentage:.2f}%)"
    )

# =========================================================
# 12. TOP IMPROVED AND WORSENED RECEIPTS
# =========================================================

comparison["Best_Thresholding_Improvement"] = comparison[
    [
        "Mean_Improvement",
        "Gaussian_Improvement",
        "Otsu_Improvement"
    ]
].max(axis=1)

comparison["Worst_Thresholding_Change"] = comparison[
    [
        "Mean_Improvement",
        "Gaussian_Improvement",
        "Otsu_Improvement"
    ]
].min(axis=1)

print("\nTOP 10 RECEIPTS WITH LARGEST THRESHOLDING IMPROVEMENT")

print(
    comparison.sort_values(
        "Best_Thresholding_Improvement",
        ascending=False
    )[
        [
            "Receipt_ID",
            "Grayscale_PSM6_WER",
            "Adaptive_Mean_WER",
            "Adaptive_Gaussian_WER",
            "Otsu_WER",
            "Best_Thresholding_Improvement"
        ]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 RECEIPTS WITH LARGEST THRESHOLDING DETERIORATION")

print(
    comparison.sort_values(
        "Worst_Thresholding_Change",
        ascending=True
    )[
        [
            "Receipt_ID",
            "Grayscale_PSM6_WER",
            "Adaptive_Mean_WER",
            "Adaptive_Gaussian_WER",
            "Otsu_WER",
            "Worst_Thresholding_Change"
        ]
    ].head(10).to_string(index=False)
)

# =========================================================
# 13. SAVE DETAILED COMPARISON
# =========================================================

comparison_file = os.path.join(
    output_folder,
    "unified_ocr_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)

# =========================================================
# 14. SAVE SUMMARY CSV
# =========================================================

summary_csv = os.path.join(
    output_folder,
    "unified_ocr_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

# =========================================================
# 15. SAVE TEXT REPORT
# =========================================================

summary_txt = os.path.join(
    output_folder,
    "unified_ocr_summary.txt"
)

with open(
    summary_txt,
    "w",
    encoding="utf-8"
) as file:

    file.write("UNIFIED OCR COMPARISON REPORT\n")

    file.write("=" * 75 + "\n\n")

    file.write(
        f"Common receipts evaluated: {len(comparison)}\n\n"
    )

    file.write(
        summary_df.to_string(index=False)
    )

    file.write("\n\nBEST METHOD PER RECEIPT\n")

    file.write(best_counts.to_string())

    file.write("\n\nPSM6 baseline mismatches: ")

    file.write(str(mismatch_count))

print("\n" + "=" * 75)

print("UNIFIED COMPARISON COMPLETED SUCCESSFULLY!")

print("=" * 75)

print("\nFiles saved:")

print(comparison_file)

print(summary_csv)

print(summary_txt)

print("\n" + "=" * 75)
