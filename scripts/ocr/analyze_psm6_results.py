
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

input_file = Path(
    "Output/PSM6_All/psm6_all_receipts_comparison.csv"
)

output_folder = Path("Output/PSM6_All/Error_Analysis")
output_folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD RESULTS
# ==========================================

df = pd.read_csv(input_file)

print("\nAvailable columns:")
print(df.columns.tolist())

# ==========================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================

required_columns = [
    "Receipt_ID",
    "WER_Percentage",
    "PSM6_WER"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column: {column}. "
            "Check your comparison CSV."
        )

df["WER_Percentage"] = pd.to_numeric(
    df["WER_Percentage"], errors="coerce"
)

df["PSM6_WER"] = pd.to_numeric(
    df["PSM6_WER"], errors="coerce"
)

df = df.dropna(
    subset=["Receipt_ID", "WER_Percentage", "PSM6_WER"]
).copy()

# Positive = PSM 6 improved
# Negative = PSM 6 worsened

df["WER_Improvement"] = (
    df["WER_Percentage"] - df["PSM6_WER"]
)

# ==========================================
# 4. FIND WORST 10 RECEIPTS
# ==========================================

worst_10 = df.sort_values(
    by="PSM6_WER",
    ascending=False
).head(10)

worst_10.to_csv(
    output_folder / "worst_10_receipts.csv",
    index=False
)

# ==========================================
# 5. FIND MOST IMPROVED 10 RECEIPTS
# ==========================================

most_improved_10 = df.sort_values(
    by="WER_Improvement",
    ascending=False
).head(10)

most_improved_10.to_csv(
    output_folder / "most_improved_10_receipts.csv",
    index=False
)

# ==========================================
# 6. FIND MOST WORSENED 10 RECEIPTS
# ==========================================

most_worsened_10 = df.sort_values(
    by="WER_Improvement",
    ascending=True
).head(10)

most_worsened_10.to_csv(
    output_folder / "most_worsened_10_receipts.csv",
    index=False
)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

display_columns = [
    "Receipt_ID",
    "WER_Percentage",
    "PSM6_WER",
    "WER_Improvement"
]

print("\n========== WORST 10 RECEIPTS ==========")
print(worst_10[display_columns].to_string(index=False))

print("\n========== MOST IMPROVED 10 ==========")
print(most_improved_10[display_columns].to_string(index=False))

print("\n========== MOST WORSENED 10 ==========")
print(most_worsened_10[display_columns].to_string(index=False))

# ==========================================
# 8. SAVE SUMMARY
# ==========================================

summary = f"""
PSM 6 OCR ERROR ANALYSIS
=======================

Total receipts analysed: {len(df)}

Average baseline WER:
{df['WER_Percentage'].mean():.2f}%

Average PSM 6 WER:
{df['PSM6_WER'].mean():.2f}%

Average WER improvement:
{df['WER_Improvement'].mean():.2f} percentage points

Improved receipts:
{(df['WER_Improvement'] > 0).sum()}

Worsened receipts:
{(df['WER_Improvement'] < 0).sum()}

Unchanged receipts:
{(df['WER_Improvement'] == 0).sum()}
"""

with open(
    output_folder / "error_analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\n" + summary)

print("\nAll results saved successfully!")
print("Output folder:", output_folder)
