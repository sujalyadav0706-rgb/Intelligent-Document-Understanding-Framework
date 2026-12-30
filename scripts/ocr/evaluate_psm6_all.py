
import cv2
import json
import re
import pytesseract
import pandas as pd

from pathlib import Path
from jiwer import wer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

dataset_folder = Path("Dataset/Raw/test")
image_folder = dataset_folder / "images"
annotation_file = dataset_folder / "annotations.jsonl"

baseline_file = Path(
    "Output/Results/multiple_receipts_ocr_results.csv"
)

output_folder = Path("Output/PSM6_All")
output_folder.mkdir(parents=True, exist_ok=True)

MAX_RECEIPTS = 361

# ==========================================
# 2. TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 3. LOAD ANNOTATIONS
# ==========================================

print("Loading annotations...")

records = []

with open(
    annotation_file,
    "r",
    encoding="utf-8"
) as file:

    for line in file:
        records.append(json.loads(line))

records = records[:MAX_RECEIPTS]

print("Receipts selected:", len(records))


# ==========================================
# 4. PROCESS ALL RECEIPTS USING PSM 6
# ==========================================

results = []

for index, record in enumerate(records, start=1):

    receipt_id = record["key"]

    image_path = image_folder / f"{receipt_id}.jpg"

    print(
        f"\nProcessing {index}/{len(records)}: {receipt_id}"
    )

    image = cv2.imread(str(image_path))

    if image is None:

        print("Image missing. Skipping.")
        continue

    # Original grayscale preprocessing
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Tesseract OCR with PSM 6
    predicted_text = pytesseract.image_to_string(
        gray,
        lang="eng",
        config="--psm 6"
    )

    # Ground truth
    reference_text = " ".join(record["words"])

    reference = normalize_text(reference_text)
    prediction = normalize_text(predicted_text)

    # Calculate WER
    error_rate = wer(
        reference,
        prediction
    ) * 100

    results.append({

        "Receipt_ID": receipt_id,

        "Reference_Words": len(reference.split()),

        "PSM6_WER": round(error_rate, 2)

    })

    print(
        "PSM 6 WER:",
        round(error_rate, 2),
        "%"
    )


# ==========================================
# 5. LOAD BASELINE RESULTS
# ==========================================

psm6_df = pd.DataFrame(results)

if psm6_df.empty:
    raise RuntimeError("No receipts were evaluated.")

baseline_df = pd.read_csv(baseline_file)

comparison_df = baseline_df.merge(
    psm6_df,
    on="Receipt_ID",
    how="inner"
)

if comparison_df.empty:
    raise RuntimeError("No matching baseline results found.")

# Positive change = PSM 6 improved
# Negative change = PSM 6 worsened

comparison_df["WER_Change"] = (
    comparison_df["WER_Percentage"]
    - comparison_df["PSM6_WER"]
).round(2)


# ==========================================
# 6. CALCULATE SUMMARY
# ==========================================

baseline_average = comparison_df[
    "WER_Percentage"
].mean()

psm6_average = comparison_df[
    "PSM6_WER"
].mean()

average_reduction = (
    baseline_average - psm6_average
)

improved = (
    comparison_df["WER_Change"] > 0
).sum()

worsened = (
    comparison_df["WER_Change"] < 0
).sum()

unchanged = (
    comparison_df["WER_Change"] == 0
).sum()


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n")
print("=" * 60)
print("FULL DATASET: BASELINE VS PSM 6")
print("=" * 60)

print("Receipts compared:", len(comparison_df))

print(
    "Baseline average WER:",
    round(baseline_average, 2),
    "%"
)

print(
    "PSM 6 average WER:",
    round(psm6_average, 2),
    "%"
)

print(
    "Average WER reduction:",
    round(average_reduction, 2),
    "percentage points"
)

print("\nReceipt-level comparison:")

print("Improved:", improved)
print("Worsened:", worsened)
print("Unchanged:", unchanged)


# ==========================================
# 8. SAVE CSV
# ==========================================

csv_path = (
    output_folder / "psm6_all_receipts_comparison.csv"
)

comparison_df.to_csv(
    csv_path,
    index=False
)


# ==========================================
# 9. SAVE SUMMARY
# ==========================================

summary_path = (
    output_folder / "psm6_evaluation_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("FULL DATASET PSM 6 EVALUATION\n")
    file.write("=============================\n")

    file.write(
        f"Receipts compared: {len(comparison_df)}\n"
    )

    file.write(
        f"Baseline average WER: {baseline_average:.2f}%\n"
    )

    file.write(
        f"PSM 6 average WER: {psm6_average:.2f}%\n"
    )

    file.write(
        f"Average WER reduction: {average_reduction:.2f} percentage points\n"
    )

    file.write(f"Improved receipts: {improved}\n")
    file.write(f"Worsened receipts: {worsened}\n")
    file.write(f"Unchanged receipts: {unchanged}\n")

    file.write("\nBaseline: Grayscale + Default Tesseract\n")
    file.write("Experiment: Grayscale + Tesseract PSM 6\n")


# ==========================================
# 10. FINAL MESSAGE
# ==========================================

print("\nResults saved successfully!")

print("CSV:", csv_path)
print("Summary:", summary_path)
