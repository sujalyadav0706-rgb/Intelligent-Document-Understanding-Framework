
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

output_folder = Path("Output/Enhanced_All")
output_folder.mkdir(parents=True, exist_ok=True)

MAX_RECEIPTS = 361

baseline_file = Path(
    "Output/Results/multiple_receipts_ocr_results.csv"
)

# ==========================================
# 2. TEXT NORMALIZATION
# ==========================================

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ==========================================
# 3. ENHANCED PREPROCESSING
# ==========================================

def preprocess_image(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    inverted = cv2.bitwise_not(binary)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            inverted,
            connectivity=8
        )
    )

    boxes = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area >= 8:
            boxes.append((x, y, w, h))

    if not boxes:
        return binary

    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[0] + b[2] for b in boxes)
    y_max = max(b[1] + b[3] for b in boxes)

    padding = 25

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(binary.shape[1], x_max + padding)
    y_max = min(binary.shape[0], y_max + padding)

    cropped = binary[y_min:y_max, x_min:x_max]

    resized = cv2.resize(
        cropped,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    return resized

# ==========================================
# 4. LOAD ANNOTATIONS
# ==========================================

print("Loading annotations...")

records = []

with open(annotation_file, "r", encoding="utf-8") as file:
    for line in file:
        records.append(json.loads(line))

records = records[:MAX_RECEIPTS]

print("Receipts selected:", len(records))

# ==========================================
# 5. PROCESS ALL RECEIPTS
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
        print("Image missing. Skipping:", receipt_id)
        continue

    enhanced = preprocess_image(image)

    predicted_text = pytesseract.image_to_string(
        enhanced,
        lang="eng",
        config="--psm 6"
    )

    reference_text = " ".join(record["words"])

    reference = normalize_text(reference_text)
    prediction = normalize_text(predicted_text)

    error_rate = wer(reference, prediction) * 100

    results.append({
        "Receipt_ID": receipt_id,
        "Reference_Words": len(reference.split()),
        "Enhanced_WER": round(error_rate, 2)
    })

    print("Enhanced WER:", round(error_rate, 2), "%")

# ==========================================
# 6. LOAD BASELINE AND COMPARE
# ==========================================

enhanced_df = pd.DataFrame(results)

if enhanced_df.empty:
    raise RuntimeError("No receipts were evaluated.")

baseline_df = pd.read_csv(baseline_file)

comparison_df = baseline_df.merge(
    enhanced_df,
    on="Receipt_ID",
    how="inner"
)

comparison_df["WER_Change"] = (
    comparison_df["WER_Percentage"]
    - comparison_df["Enhanced_WER"]
).round(2)

# ==========================================
# 7. SUMMARY
# ==========================================

baseline_average = comparison_df["WER_Percentage"].mean()
enhanced_average = comparison_df["Enhanced_WER"].mean()

average_reduction = baseline_average - enhanced_average

print("\n========== FULL DATASET COMPARISON ==========")

print("Receipts compared:", len(comparison_df))

print("Baseline average WER:",
      round(baseline_average, 2), "%")

print("Enhanced average WER:",
      round(enhanced_average, 2), "%")

print("WER reduction:",
      round(average_reduction, 2),
      "percentage points")

# ==========================================
# 8. SAVE RESULTS
# ==========================================

comparison_path = (
    output_folder / "all_receipts_wer_comparison.csv"
)

comparison_df.to_csv(comparison_path, index=False)

summary_path = (
    output_folder / "enhanced_evaluation_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("FULL DATASET OCR COMPARISON\n")
    file.write("===========================\n")
    file.write(
        f"Receipts compared: {len(comparison_df)}\n"
    )
    file.write(
        f"Baseline average WER: {baseline_average:.2f}%\n"
    )
    file.write(
        f"Enhanced average WER: {enhanced_average:.2f}%\n"
    )
    file.write(
        f"WER reduction: {average_reduction:.2f} percentage points\n"
    )
    file.write("Baseline: Grayscale + Tesseract\n")
    file.write(
        "Enhanced: Grayscale + Gaussian Blur + "
        "Otsu Thresholding + Cropping + Resizing + Tesseract\n"
    )

print("\nResults saved!")
print("CSV:", comparison_path)
print("Summary:", summary_path)
