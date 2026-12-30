
import cv2
import json
import pytesseract

from pathlib import Path

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

image_folder = Path("Dataset/Raw/test/images")
annotation_file = Path("Dataset/Raw/test/annotations.jsonl")

receipt_ids = [
    "X51005663309",
    "X51006619782",
    "X51005361906",
    "X51007846360",
    "X51007103597"
]

output_folder = Path("Output/PSM6_All/Receipt_Inspection")
output_folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD ANNOTATIONS
# ==========================================

annotations = []

with open(annotation_file, "r", encoding="utf-8") as file:
    for line in file:
        annotations.append(json.loads(line))

# ==========================================
# 3. PROCESS EACH RECEIPT
# ==========================================

for receipt_id in receipt_ids:

    print("\n" + "=" * 65)
    print("RECEIPT:", receipt_id)
    print("=" * 65)

    # Find corresponding image
    matches = list(image_folder.glob(receipt_id + ".*"))

    if not matches:
        print("Image not found in dataset.")
        continue

    image_path = matches[0]

    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read image.")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Find matching annotation
    matching_record = None

    for record in annotations:
        if receipt_id in json.dumps(record):
            matching_record = record
            break

    if matching_record is None:
        reference_text = "REFERENCE NOT FOUND"
    else:
        reference_text = " ".join(
            matching_record["words"]
        )

    # Baseline OCR
    baseline_text = pytesseract.image_to_string(
        gray,
        lang="eng"
    )

    # PSM 6 OCR
    psm6_text = pytesseract.image_to_string(
        gray,
        lang="eng",
        config="--psm 6"
    )

    # Display results
    print("\n--- REFERENCE TEXT ---")
    print(reference_text)

    print("\n--- BASELINE OCR ---")
    print(baseline_text)

    print("\n--- PSM 6 OCR ---")
    print(psm6_text)

    # Save individual receipt comparison
    report_path = output_folder / f"{receipt_id}.txt"

    with open(report_path, "w", encoding="utf-8") as report:

        report.write("RECEIPT ID: " + receipt_id + "\n\n")

        report.write("REFERENCE TEXT\n")
        report.write(reference_text + "\n\n")

        report.write("BASELINE OCR\n")
        report.write(baseline_text + "\n\n")

        report.write("PSM 6 OCR\n")
        report.write(psm6_text + "\n")

    print("\nSaved:", report_path)

print("\nAll receipt inspections completed!")
