
import cv2
import json
import re
import pytesseract
import pandas as pd

from pathlib import Path
from jiwer import wer

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

dataset_folder = Path("Dataset/Raw/test")
image_folder = dataset_folder / "images"
annotation_file = dataset_folder / "annotations.jsonl"

output_folder = Path("Output/Results")
output_folder.mkdir(parents=True, exist_ok=True)

# Number of receipts for the pilot experiment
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
# 3. LOAD GROUND-TRUTH ANNOTATIONS
# ==========================================

print("Loading test annotations...")

records = []

with open(annotation_file, "r", encoding="utf-8") as file:

    for line in file:
        records.append(json.loads(line))

# Select first 20 test receipts
records = records[:MAX_RECEIPTS]

print("Receipts selected:", len(records))

# ==========================================
# 4. PROCESS EACH RECEIPT
# ==========================================

results = []

for index, record in enumerate(records, start=1):

    receipt_id = record["key"]

    image_path = image_folder / f"{receipt_id}.jpg"

    print(f"\nProcessing receipt {index}/{len(records)}: {receipt_id}")

    # Load image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Image not found. Skipping:", receipt_id)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Perform OCR
    predicted_text = pytesseract.image_to_string(
        gray,
        lang="eng"
    )

    # Get ground-truth text
    reference_text = " ".join(record["words"])

    # Normalize both texts
    reference = normalize_text(reference_text)
    prediction = normalize_text(predicted_text)

    # Calculate WER
    error_rate = wer(reference, prediction)

    # Save individual result
    results.append({
        "Receipt_ID": receipt_id,
        "Reference_Words": len(reference.split()),
        "WER_Percentage": round(error_rate * 100, 2)
    })

    print("WER:", round(error_rate * 100, 2), "%")

# ==========================================
# 5. CREATE RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError("No receipts were successfully processed.")

# Calculate average WER across receipts
average_wer = results_df["WER_Percentage"].mean()

# ==========================================
# 6. DISPLAY SUMMARY
# ==========================================

print("\n========== MULTI-RECEIPT OCR RESULTS ==========")

print(results_df.to_string(index=False))

print("\nReceipts successfully evaluated:", len(results_df))

print("Average WER:",
      round(average_wer, 2), "%")

# ==========================================
# 7. SAVE RESULTS
# ==========================================

csv_path = output_folder / "multiple_receipts_ocr_results.csv"

results_df.to_csv(csv_path, index=False)

summary_path = output_folder / "multiple_receipts_ocr_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("MULTI-RECEIPT OCR EVALUATION\n")
    file.write("============================\n")
    file.write(f"Receipts evaluated: {len(results_df)}\n")
    file.write(f"Average WER: {average_wer:.2f}%\n")
    file.write("Preprocessing: Grayscale\n")
    file.write("OCR Engine: Tesseract\n")

print("\nResults saved successfully!")
print("CSV:", csv_path)
print("Summary:", summary_path)
