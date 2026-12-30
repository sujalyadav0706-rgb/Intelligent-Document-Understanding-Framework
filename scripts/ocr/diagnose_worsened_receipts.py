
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

output_folder = Path("Output/Worsened_Receipt_Diagnosis")
text_folder = output_folder / "OCR_Text"
image_output_folder = output_folder / "Processed_Images"

text_folder.mkdir(parents=True, exist_ok=True)
image_output_folder.mkdir(parents=True, exist_ok=True)

baseline_file = Path(
    "Output/Results/multiple_receipts_ocr_results.csv"
)

# Three receipts whose WER became worse
TARGET_RECEIPTS = [
    "X51006556806",
    "X51006556865",
    "X51006828199"
]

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

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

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

annotation_records = {}

with open(
    annotation_file,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        record = json.loads(line)

        annotation_records[record["key"]] = record

print("Annotations loaded:", len(annotation_records))


# ==========================================
# 5. LOAD BASELINE RESULTS
# ==========================================

baseline_df = pd.read_csv(baseline_file)

baseline_lookup = dict(
    zip(
        baseline_df["Receipt_ID"],
        baseline_df["WER_Percentage"]
    )
)


# ==========================================
# 6. PROCESS THREE RECEIPTS
# ==========================================

results = []

for index, receipt_id in enumerate(
    TARGET_RECEIPTS,
    start=1
):

    print("\n" + "=" * 55)
    print(f"Receipt {index}/3: {receipt_id}")
    print("=" * 55)

    # Check annotation
    if receipt_id not in annotation_records:

        print("Annotation not found. Skipping.")
        continue

    record = annotation_records[receipt_id]

    # Load image
    image_path = image_folder / f"{receipt_id}.jpg"

    image = cv2.imread(str(image_path))

    if image is None:

        print("Image not found. Skipping.")
        continue

    # ======================================
    # A. BASELINE OCR
    # ======================================

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    baseline_text = pytesseract.image_to_string(
        gray,
        lang="eng"
    )

    # ======================================
    # B. ENHANCED OCR
    # ======================================

    enhanced_image = preprocess_image(image)

    enhanced_text = pytesseract.image_to_string(
        enhanced_image,
        lang="eng",
        config="--psm 6"
    )

    # ======================================
    # C. GROUND TRUTH
    # ======================================

    reference_text = " ".join(record["words"])

    # Normalize all text
    reference = normalize_text(reference_text)

    baseline_prediction = normalize_text(
        baseline_text
    )

    enhanced_prediction = normalize_text(
        enhanced_text
    )

    # ======================================
    # D. CALCULATE WER
    # ======================================

    baseline_wer = wer(
        reference,
        baseline_prediction
    ) * 100

    enhanced_wer = wer(
        reference,
        enhanced_prediction
    ) * 100

    difference = baseline_wer - enhanced_wer

    # Positive = enhanced improved
    # Negative = enhanced worsened

    original_baseline_wer = baseline_lookup.get(
        receipt_id,
        None
    )

    # ======================================
    # E. SAVE OCR TEXT
    # ======================================

    text_file = text_folder / f"{receipt_id}_comparison.txt"

    with open(
        text_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("RECEIPT ID: " + receipt_id + "\n")
        file.write("=" * 60 + "\n\n")

        file.write("GROUND TRUTH ANNOTATION\n")
        file.write("-" * 60 + "\n")
        file.write(reference_text + "\n\n")

        file.write("BASELINE OCR OUTPUT\n")
        file.write("-" * 60 + "\n")
        file.write(baseline_text + "\n\n")

        file.write("ENHANCED OCR OUTPUT\n")
        file.write("-" * 60 + "\n")
        file.write(enhanced_text + "\n\n")

        file.write("WER COMPARISON\n")
        file.write("-" * 60 + "\n")

        file.write(
            f"Baseline WER: {baseline_wer:.2f}%\n"
        )

        file.write(
            f"Enhanced WER: {enhanced_wer:.2f}%\n"
        )

        file.write(
            f"WER Change: {difference:.2f} percentage points\n"
        )

    # ======================================
    # F. SAVE PROCESSED IMAGES
    # ======================================

    cv2.imwrite(
        str(image_output_folder / f"{receipt_id}_grayscale.jpg"),
        gray
    )

    cv2.imwrite(
        str(image_output_folder / f"{receipt_id}_enhanced.jpg"),
        enhanced_image
    )

    # ======================================
    # G. STORE RESULTS
    # ======================================

    results.append({

        "Receipt_ID": receipt_id,

        "Original_Baseline_WER": (
            original_baseline_wer
        ),

        "Recalculated_Baseline_WER": round(
            baseline_wer, 2
        ),

        "Enhanced_WER": round(
            enhanced_wer, 2
        ),

        "WER_Change": round(
            difference, 2
        )

    })

    print(
        f"Original CSV Baseline: {original_baseline_wer}%"
    )

    print(
        f"Recalculated Baseline: {baseline_wer:.2f}%"
    )

    print(
        f"Enhanced WER: {enhanced_wer:.2f}%"
    )

    print(
        f"WER Change: {difference:.2f} percentage points"
    )

    if difference > 0:

        print("Result: Enhanced preprocessing improved.")

    elif difference < 0:

        print("Result: Enhanced preprocessing worsened.")

    else:

        print("Result: No change.")


# ==========================================
# 7. SAVE COMPARISON CSV
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:

    raise RuntimeError(
        "No receipts were successfully processed."
    )

csv_path = output_folder / "diagnosis_comparison.csv"

results_df.to_csv(
    csv_path,
    index=False
)

# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n")
print("=" * 65)
print("THREE RECEIPT DIAGNOSTIC SUMMARY")
print("=" * 65)

print(
    results_df.to_string(index=False)
)

print("\nDiagnostic files saved in:")
print(output_folder)

print("\nCSV:", csv_path)
print("OCR text folder:", text_folder)
print("Processed images folder:", image_output_folder)

print("\nDiagnosis completed!")
