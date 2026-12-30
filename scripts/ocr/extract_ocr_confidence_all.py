
import os
import re
import json
import cv2
import pandas as pd
import numpy as np
import pytesseract

from pytesseract import Output
from jiwer import wer
from tqdm import tqdm

# ============================================================
# 1. CONFIGURATION
# ============================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

ANNOTATION_FILE = os.path.join(
    "Dataset", "Raw", "test", "annotations.jsonl"
)

IMAGE_FOLDER = os.path.join(
    "Dataset", "Raw", "test", "images"
)

OUTPUT_FOLDER = os.path.join(
    "Output",
    "PSM6_All",
    "Confidence_Analysis"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 3. LOAD ANNOTATIONS
# ============================================================

print("=" * 70)
print("OCR CONFIDENCE ANALYSIS")
print("=" * 70)

annotations = []

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if line.strip():

            annotations.append(json.loads(line))

print("Annotations loaded:", len(annotations))


# ============================================================
# 4. PREPARE RECEIPTS
# ============================================================

receipts = []

for record in annotations:

    receipt_id = str(record["key"])

    image_path = os.path.join(
        IMAGE_FOLDER,
        receipt_id + ".jpg"
    )

    if not os.path.exists(image_path):
        continue

    reference_text = " ".join(record["words"])

    receipts.append({
        "Receipt_ID": receipt_id,
        "Image_Path": image_path,
        "Reference": normalize_text(reference_text)
    })

print("Valid receipts:", len(receipts))


# ============================================================
# 5. EXTRACT CONFIDENCE AND OCR TEXT
# ============================================================

results = []

for receipt in tqdm(
    receipts,
    desc="Extracting OCR confidence"
):

    image = cv2.imread(receipt["Image_Path"])

    if image is None:
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    try:

        ocr_data = pytesseract.image_to_data(
            gray,
            lang="eng",
            config="--oem 3 --psm 6",
            output_type=Output.DATAFRAME
        )

        # Remove rows without recognized text
        valid_data = ocr_data[
            ocr_data["text"].notna()
        ].copy()

        valid_data["text"] = (
            valid_data["text"].astype(str).str.strip()
        )

        valid_data = valid_data[
            valid_data["text"] != ""
        ]

        # Convert confidence values to numeric
        valid_data["conf"] = pd.to_numeric(
            valid_data["conf"],
            errors="coerce"
        )

        # Exclude invalid confidence values
        valid_data = valid_data[
            valid_data["conf"].notna()
            & (valid_data["conf"] >= 0)
        ]

        recognized_words = valid_data["text"].tolist()

        confidence_values = (
            valid_data["conf"].to_numpy(dtype=float)
        )

        prediction = normalize_text(
            " ".join(recognized_words)
        )

        actual_wer = wer(
            receipt["Reference"],
            prediction
        ) * 100

        if len(confidence_values) > 0:

            mean_confidence = np.mean(
                confidence_values
            )

            median_confidence = np.median(
                confidence_values
            )

            min_confidence = np.min(
                confidence_values
            )

            low_confidence_words = int(
                np.sum(confidence_values < 50)
            )

            high_confidence_words = int(
                np.sum(confidence_values >= 80)
            )

        else:

            mean_confidence = np.nan
            median_confidence = np.nan
            min_confidence = np.nan
            low_confidence_words = 0
            high_confidence_words = 0

        results.append({

            "Receipt_ID": receipt["Receipt_ID"],

            "Recognized_Words": len(recognized_words),

            "Mean_Confidence": mean_confidence,

            "Median_Confidence": median_confidence,

            "Minimum_Confidence": min_confidence,

            "Low_Confidence_Words": low_confidence_words,

            "High_Confidence_Words": high_confidence_words,

            "WER": actual_wer

        })

    except Exception as error:

        print(
            "\nError processing:",
            receipt["Receipt_ID"],
            error
        )


# ============================================================
# 6. SAVE RECEIPT-WISE RESULTS
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "ocr_confidence_results.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print("\nResults saved:", csv_path)


# ============================================================
# 7. CALCULATE SUMMARY
# ============================================================

summary = {

    "Total_Receipts": len(df),

    "Mean_Confidence": df[
        "Mean_Confidence"
    ].mean(),

    "Median_Confidence": df[
        "Mean_Confidence"
    ].median(),

    "Average_WER": df[
        "WER"
    ].mean(),

    "Average_Recognized_Words": df[
        "Recognized_Words"
    ].mean(),

    "Total_Low_Confidence_Words": df[
        "Low_Confidence_Words"
    ].sum(),

    "Total_High_Confidence_Words": df[
        "High_Confidence_Words"
    ].sum()

}

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "ocr_confidence_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    for key, value in summary.items():

        file.write(f"{key}: {value}\n")


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("OCR CONFIDENCE ANALYSIS SUMMARY")
print("=" * 70)

for key, value in summary.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.2f}")

    else:
        print(f"{key}: {value}")

print("\nExperiment completed successfully!")

print("Output folder:", OUTPUT_FOLDER)
