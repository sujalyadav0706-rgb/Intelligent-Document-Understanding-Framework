
import os
import pandas as pd

print("=" * 70)
print("ADAPTIVE THRESHOLDING COMPARISON")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

mean_file = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "adaptive_mean_all_receipts_results.csv"
)

gaussian_file = (
    "Output/PSM6_All/Adaptive_Gaussian_All/"
    "adaptive_gaussian_all_receipts_results.csv"
)

output_folder = (
    "Output/PSM6_All/Thresholding_Comparison"
)

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD RESULTS
# ---------------------------------------------------------

print("\nLoading Adaptive Mean results...")
mean_df = pd.read_csv(mean_file)

print("Loading Adaptive Gaussian results...")
gaussian_df = pd.read_csv(gaussian_file)

print("Both files loaded successfully!")

# ---------------------------------------------------------
# 3. SELECT REQUIRED COLUMNS
# ---------------------------------------------------------

mean_df = mean_df[
    [
        "Receipt_ID",
        "PSM6_WER",
        "Adaptive_Mean_WER"
    ]
].copy()

gaussian_df = gaussian_df[
    [
        "Receipt_ID",
        "PSM6_WER",
        "Adaptive_Gaussian_WER"
    ]
].copy()

# ---------------------------------------------------------
# 4. REMOVE DUPLICATE RECEIPT IDs
# ---------------------------------------------------------

mean_df = mean_df.drop_duplicates(
    subset=["Receipt_ID"]
)

gaussian_df = gaussian_df.drop_duplicates(
    subset=["Receipt_ID"]
)

# ---------------------------------------------------------
# 5. MATCH COMMON RECEIPTS
# ---------------------------------------------------------

comparison = pd.merge(
    mean_df,
    gaussian_df,
    on="Receipt_ID",
    how="inner",
    suffixes=("_Mean", "_Gaussian")
)

# ---------------------------------------------------------
# 6. VERIFY PSM6 BASELINE
# ---------------------------------------------------------

comparison["PSM6_WER"] = comparison[
    "PSM6_WER_Mean"
]

comparison["PSM6_Baseline_Difference"] = (
    comparison["PSM6_WER_Mean"]
    - comparison["PSM6_WER_Gaussian"]
).abs()

baseline_mismatches = comparison[
    comparison["PSM6_Baseline_Difference"] > 0.011
]

if len(baseline_mismatches) > 0:
    print("\nWARNING: PSM6 baseline values differ between files.")
    print("Mismatched receipts:", len(baseline_mismatches))
    print("Check these records before interpreting the comparison.")

# ---------------------------------------------------------
# 7. CALCULATE IMPROVEMENT
# ---------------------------------------------------------

# Positive improvement means lower WER than PSM6.

comparison["Mean_Improvement"] = (
    comparison["PSM6_WER"]
    - comparison["Adaptive_Mean_WER"]
)

comparison["Gaussian_Improvement"] = (
    comparison["PSM6_WER"]
    - comparison["Adaptive_Gaussian_WER"]
)

# Direct comparison between the two thresholding methods.
comparison["Gaussian_vs_Mean_Improvement"] = (
    comparison["Adaptive_Mean_WER"]
    - comparison["Adaptive_Gaussian_WER"]
)

# Positive value means Gaussian has lower WER.

# ---------------------------------------------------------
# 8. IDENTIFY BEST METHOD PER RECEIPT
# ---------------------------------------------------------

def find_best_method(row):

    methods = {
        "Grayscale PSM6": row["PSM6_WER"],
        "Adaptive Mean": row["Adaptive_Mean_WER"],
        "Adaptive Gaussian": row["Adaptive_Gaussian_WER"]
    }

    return min(methods, key=methods.get)


comparison["Best_Method"] = comparison.apply(
    find_best_method,
    axis=1
)

# ---------------------------------------------------------
# 9. CALCULATE SUMMARY METRICS
# ---------------------------------------------------------

total = len(comparison)

psm6_avg = comparison["PSM6_WER"].mean()

mean_avg = comparison["Adaptive_Mean_WER"].mean()

gaussian_avg = comparison["Adaptive_Gaussian_WER"].mean()

mean_improved = (
    comparison["Mean_Improvement"] > 0
).sum()

mean_worsened = (
    comparison["Mean_Improvement"] < 0
).sum()

mean_unchanged = (
    comparison["Mean_Improvement"] == 0
).sum()

gaussian_improved = (
    comparison["Gaussian_Improvement"] > 0
).sum()

gaussian_worsened = (
    comparison["Gaussian_Improvement"] < 0
).sum()

gaussian_unchanged = (
    comparison["Gaussian_Improvement"] == 0
).sum()

gaussian_better = (
    comparison["Gaussian_vs_Mean_Improvement"] > 0
).sum()

mean_better = (
    comparison["Gaussian_vs_Mean_Improvement"] < 0
).sum()

equal_thresholding = (
    comparison["Gaussian_vs_Mean_Improvement"] == 0
).sum()

best_counts = comparison["Best_Method"].value_counts()

# ---------------------------------------------------------
# 10. PRINT RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("COMMON DATASET INFORMATION")
print("=" * 70)

print(f"\nAdaptive Mean receipts: {len(mean_df)}")
print(f"Adaptive Gaussian receipts: {len(gaussian_df)}")
print(f"Common receipts evaluated: {total}")

print("\n" + "=" * 70)
print("AVERAGE WORD ERROR RATE")
print("=" * 70)

print(f"\nGrayscale PSM6:       {psm6_avg:.2f}%")
print(f"Adaptive Mean PSM6:   {mean_avg:.2f}%")
print(f"Adaptive Gaussian:    {gaussian_avg:.2f}%")

print("\nAverage improvement compared with PSM6:")

print(
    f"Adaptive Mean: "
    f"{psm6_avg - mean_avg:+.2f} percentage points"
)

print(
    f"Adaptive Gaussian: "
    f"{psm6_avg - gaussian_avg:+.2f} percentage points"
)

# ---------------------------------------------------------
# 11. INDIVIDUAL METHOD COMPARISON
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("ADAPTIVE MEAN VS PSM6")
print("=" * 70)

print(f"\nImproved:  {mean_improved}")
print(f"Worsened:  {mean_worsened}")
print(f"Unchanged: {mean_unchanged}")

print("\n" + "=" * 70)
print("ADAPTIVE GAUSSIAN VS PSM6")
print("=" * 70)

print(f"\nImproved:  {gaussian_improved}")
print(f"Worsened:  {gaussian_worsened}")
print(f"Unchanged: {gaussian_unchanged}")

# ---------------------------------------------------------
# 12. DIRECT MEAN VS GAUSSIAN COMPARISON
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("ADAPTIVE MEAN VS ADAPTIVE GAUSSIAN")
print("=" * 70)

print(f"\nGaussian performed better: {gaussian_better}")
print(f"Mean performed better:     {mean_better}")
print(f"Equal WER:                 {equal_thresholding}")

print("\n" + "=" * 70)
print("BEST METHOD PER RECEIPT")
print("=" * 70)

for method in [
    "Grayscale PSM6",
    "Adaptive Mean",
    "Adaptive Gaussian"
]:

    count = int(best_counts.get(method, 0))

    print(
        f"{method}: {count} receipts "
        f"({count / total * 100:.2f}%)"
    )

# ---------------------------------------------------------
# 13. SAVE DETAILED COMPARISON CSV
# ---------------------------------------------------------

comparison = comparison.drop(
    columns=[
        "PSM6_WER_Mean",
        "PSM6_WER_Gaussian",
        "PSM6_Baseline_Difference"
    ]
)

comparison_file = os.path.join(
    output_folder,
    "adaptive_thresholding_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)

# ---------------------------------------------------------
# 14. SAVE SUMMARY REPORT
# ---------------------------------------------------------

summary_file = os.path.join(
    output_folder,
    "adaptive_thresholding_comparison_summary.txt"
)

with open(summary_file, "w", encoding="utf-8") as file:

    file.write("=" * 70 + "\n")
    file.write("ADAPTIVE THRESHOLDING COMPARISON REPORT\n")
    file.write("=" * 70 + "\n\n")

    file.write("DATASET INFORMATION\n")
    file.write("-" * 70 + "\n")

    file.write(f"Adaptive Mean receipts: {len(mean_df)}\n")
    file.write(f"Adaptive Gaussian receipts: {len(gaussian_df)}\n")
    file.write(f"Common receipts evaluated: {total}\n\n")

    file.write("AVERAGE WER\n")
    file.write("-" * 70 + "\n")

    file.write(f"Grayscale PSM6: {psm6_avg:.2f}%\n")
    file.write(f"Adaptive Mean: {mean_avg:.2f}%\n")
    file.write(f"Adaptive Gaussian: {gaussian_avg:.2f}%\n\n")

    file.write("IMPROVEMENT COMPARED WITH PSM6\n")
    file.write("-" * 70 + "\n")

    file.write(
        f"Adaptive Mean: {psm6_avg - mean_avg:+.2f} pp\n"
    )

    file.write(
        f"Adaptive Gaussian: {psm6_avg - gaussian_avg:+.2f} pp\n\n"
    )

    file.write("ADAPTIVE MEAN VS PSM6\n")
    file.write("-" * 70 + "\n")

    file.write(f"Improved: {mean_improved}\n")
    file.write(f"Worsened: {mean_worsened}\n")
    file.write(f"Unchanged: {mean_unchanged}\n\n")

    file.write("ADAPTIVE GAUSSIAN VS PSM6\n")
    file.write("-" * 70 + "\n")

    file.write(f"Improved: {gaussian_improved}\n")
    file.write(f"Worsened: {gaussian_worsened}\n")
    file.write(f"Unchanged: {gaussian_unchanged}\n\n")

    file.write("DIRECT THRESHOLDING COMPARISON\n")
    file.write("-" * 70 + "\n")

    file.write(f"Gaussian performed better: {gaussian_better}\n")
    file.write(f"Mean performed better: {mean_better}\n")
    file.write(f"Equal WER: {equal_thresholding}\n\n")

    file.write("BEST METHOD PER RECEIPT\n")
    file.write("-" * 70 + "\n")

    for method in [
        "Grayscale PSM6",
        "Adaptive Mean",
        "Adaptive Gaussian"
    ]:

        count = int(best_counts.get(method, 0))

        file.write(
            f"{method}: {count} "
            f"({count / total * 100:.2f}%)\n"
        )

print("\n" + "=" * 70)
print("COMPARISON COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nFiles saved:")
print(comparison_file)
print(summary_file)

print("\n" + "=" * 70)
