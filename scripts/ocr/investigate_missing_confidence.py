
import os
import json
import cv2
import pytesseract
import pandas as pd
from pytesseract import Output

# Tesseract configuration
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMAGE_DIR = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "images"
)

ANNOTATION_FILE = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "annotations.jsonl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "PSM6_All",
    "Confidence_Analysis",
    "Missing_Confidence_Investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_IDS = [
    "X51005749904",
    "X51006619564",
    "X51006619703",
    "X51006620182"
]

print("=" * 65)
print("MISSING OCR CONFIDENCE INVESTIGATION")
print("=" * 65)

# Load annotations
annotations = {}

with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        annotations[record["key"]] = record

summary = []

for receipt_id in TARGET_IDS:

    print("\n" + "=" * 60)
    print("Receipt:", receipt_id)
    print("=" * 60)

    image_path = os.path.join(
        IMAGE_DIR, receipt_id + ".jpg"
    )

    if not os.path.exists(image_path):
        print("Image not found!")
        continue

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image!")
        continue

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    data = pytesseract.image_to_data(
        gray,
        lang="eng",
        config="--oem 3 --psm 6",
        output_type=Output.DATAFRAME
    )

    data["conf"] = pd.to_numeric(
        data["conf"], errors="coerce"
    )

    valid = data[
        data["text"].fillna("").astype(str).str.strip().ne("")
        & (data["conf"] >= 0)
    ].copy()

    recognized_text = " ".join(
        valid["text"].astype(str).tolist()
    )

    record = annotations.get(receipt_id, {})

    reference_text = " ".join(
        record.get("words", [])
    )

    print("Image dimensions:", image.shape)
    print("Annotation words:", len(record.get("words", [])))
    print("Tesseract data rows:", len(data))
    print("Valid recognized words:", len(valid))
    print("Recognized text:")
    print(recognized_text[:1500])

    print("\nGround truth:")
    print(reference_text[:1500])

    if len(valid) > 0:
        print("\nConfidence statistics:")
        print(valid["conf"].describe())

        valid.to_csv(
            os.path.join(
                OUTPUT_DIR,
                receipt_id + "_word_confidence.csv"
            ),
            index=False
        )

    else:
        print("\nNo usable word-level confidence values found.")

    summary.append({
        "Receipt_ID": receipt_id,
        "Image_Width": image.shape[1],
        "Image_Height": image.shape[0],
        "Annotation_Words": len(record.get("words", [])),
        "Tesseract_Rows": len(data),
        "Valid_Recognized_Words": len(valid),
        "Mean_Confidence": (
            valid["conf"].mean() if len(valid) else None
        ),
        "Recognized_Text": recognized_text
    })

    # Save OCR text separately
    with open(
        os.path.join(OUTPUT_DIR, receipt_id + "_ocr.txt"),
        "w",
        encoding="utf-8"
    ) as file:
        file.write(recognized_text)

pd.DataFrame(summary).to_csv(
    os.path.join(OUTPUT_DIR, "missing_confidence_summary.csv"),
    index=False
)

print("\n" + "=" * 65)
print("INVESTIGATION COMPLETED")
print("Output folder:", OUTPUT_DIR)
print("=" * 65)
