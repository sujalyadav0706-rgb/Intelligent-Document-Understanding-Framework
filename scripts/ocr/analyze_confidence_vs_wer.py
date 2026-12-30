
import os
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# OCR CONFIDENCE VS WER ANALYSIS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "PSM6_All",
    "Confidence_Analysis",
    "ocr_confidence_results.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "PSM6_All",
    "Confidence_Analysis",
    "Confidence_vs_WER"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("OCR CONFIDENCE VS WER ANALYSIS")
print("=" * 65)

# Load results
df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Mean_Confidence",
    "Median_Confidence",
    "WER"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df = df.dropna(subset=required_columns).copy()

print(f"\nValid receipts: {len(df)}")

# ============================================================
# 1. CORRELATION ANALYSIS
# ============================================================

pearson = df["Mean_Confidence"].corr(
    df["WER"],
    method="pearson"
)

spearman = df["Mean_Confidence"].corr(
    df["WER"],
    method="spearman"
)

print("\n1. CORRELATION RESULTS")
print("-" * 45)

print(f"Pearson correlation:  {pearson:.4f}")
print(f"Spearman correlation: {spearman:.4f}")

# ============================================================
# 2. CONFIDENCE GROUP ANALYSIS
# ============================================================

bins = [0, 50, 60, 70, 80, 90, 100]
labels = [
    "0-50",
    "50-60",
    "60-70",
    "70-80",
    "80-90",
    "90-100"
]

df["Confidence_Group"] = pd.cut(
    df["Mean_Confidence"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

group_summary = (
    df.groupby("Confidence_Group", observed=False)
    .agg(
        Receipt_Count=("WER", "count"),
        Average_Confidence=("Mean_Confidence", "mean"),
        Average_WER=("WER", "mean"),
        Median_WER=("WER", "median")
    )
    .reset_index()
)

print("\n2. CONFIDENCE GROUP RESULTS")
print("-" * 65)
print(group_summary.to_string(index=False))

group_summary.to_csv(
    os.path.join(OUTPUT_DIR, "confidence_group_analysis.csv"),
    index=False
)

# ============================================================
# 3. HIGH-CONFIDENCE RECEIPTS WITH HIGH WER
# ============================================================

high_confidence_errors = df[
    (df["Mean_Confidence"] >= 80) &
    (df["WER"] >= 50)
].sort_values("WER", ascending=False)

high_confidence_errors.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "high_confidence_high_error_receipts.csv"
    ),
    index=False
)

print("\n3. HIGH CONFIDENCE BUT HIGH OCR ERROR")
print("-" * 65)
print(f"Number of receipts: {len(high_confidence_errors)}")

print(
    high_confidence_errors[
        ["Receipt_ID", "Mean_Confidence", "WER"]
    ].head(10).to_string(index=False)
)

# ============================================================
# 4. LOW-CONFIDENCE RECEIPTS WITH LOW WER
# ============================================================

low_confidence_good = df[
    (df["Mean_Confidence"] < 50) &
    (df["WER"] < 20)
].sort_values("WER")

low_confidence_good.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "low_confidence_low_error_receipts.csv"
    ),
    index=False
)

print("\n4. LOW CONFIDENCE BUT LOW OCR ERROR")
print("-" * 65)
print(f"Number of receipts: {len(low_confidence_good)}")

print(
    low_confidence_good[
        ["Receipt_ID", "Mean_Confidence", "WER"]
    ].head(10).to_string(index=False)
)

# ============================================================
# 5. SCATTER PLOT
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Mean_Confidence"],
    df["WER"],
    alpha=0.6
)

plt.xlabel("Mean OCR Confidence")
plt.ylabel("Word Error Rate (%)")
plt.title("OCR Confidence vs Word Error Rate")

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confidence_vs_wer_scatter.png"),
    dpi=300
)

plt.close()

# ============================================================
# 6. CONFIDENCE GROUP BAR CHART
# ============================================================

plot_data = group_summary.dropna(subset=["Average_WER"])

plt.figure(figsize=(10, 6))

plt.bar(
    plot_data["Confidence_Group"].astype(str),
    plot_data["Average_WER"]
)

plt.xlabel("Mean Confidence Range")
plt.ylabel("Average WER (%)")
plt.title("Average WER Across OCR Confidence Groups")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confidence_group_wer.png"),
    dpi=300
)

plt.close()

# ============================================================
# 7. SAVE TEXT SUMMARY
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "confidence_vs_wer_summary.txt"
)

with open(summary_file, "w", encoding="utf-8") as file:

    file.write("OCR CONFIDENCE VS WER ANALYSIS\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Total receipts: {len(df)}\n")
    file.write(f"Pearson correlation: {pearson:.4f}\n")
    file.write(f"Spearman correlation: {spearman:.4f}\n\n")

    file.write("CONFIDENCE GROUP ANALYSIS\n")
    file.write("-" * 55 + "\n")

    file.write(group_summary.to_string(index=False))

    file.write("\n\nHIGH CONFIDENCE / HIGH ERROR RECEIPTS\n")
    file.write(f"Count: {len(high_confidence_errors)}\n")

    file.write("\nLOW CONFIDENCE / LOW ERROR RECEIPTS\n")
    file.write(f"Count: {len(low_confidence_good)}\n")

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"\nAll results saved in:\n{OUTPUT_DIR}")
