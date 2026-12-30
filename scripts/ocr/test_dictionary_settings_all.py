
import os
import json
import re
import cv2
import pandas as pd
import pytesseract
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
    "Dictionary_Settings"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 2. EXPERIMENT CONFIGURATIONS
# ============================================================

EXPERIMENTS = {
    "Default": {
        "load_system_dawg": 1,
        "load_freq_dawg": 1
    },

    "No_System_Dictionary": {
        "load_system_dawg": 0,
        "load_freq_dawg": 1
    },

    "No_Frequency_Dictionary": {
        "load_system_dawg": 1,
        "load_freq_dawg": 0
    },

    "No_Dictionaries": {
        "load_system_dawg": 0,
        "load_freq_dawg": 0
    }
}

# ============================================================
# 3. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 4. LOAD ANNOTATIONS
# ============================================================

print("=" * 70)
print("DICTIONARY SETTINGS OCR EXPERIMENT")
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
# 5. PREPARE VALID RECEIPTS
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
# 6. RUN OCR EXPERIMENTS
# ============================================================

results = []

for receipt in tqdm(
    receipts,
    desc="Processing receipts"
):

    image = cv2.imread(receipt["Image_Path"])

    if image is None:
        print(
            "\nCould not read:",
            receipt["Receipt_ID"]
        )
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    result = {
        "Receipt_ID": receipt["Receipt_ID"]
    }

    for experiment_name, settings in EXPERIMENTS.items():

        config = (
            "--oem 3 --psm 6 "
            f"-c load_system_dawg={settings['load_system_dawg']} "
            f"-c load_freq_dawg={settings['load_freq_dawg']}"
        )

        try:

            prediction = pytesseract.image_to_string(
                gray,
                lang="eng",
                config=config
            )

            normalized_prediction = normalize_text(
                prediction
            )

            error = wer(
                receipt["Reference"],
                normalized_prediction
            ) * 100

            result[experiment_name + "_WER"] = error

        except Exception as error:

            print(
                "\nError:",
                receipt["Receipt_ID"],
                experiment_name,
                error
            )

            result[experiment_name + "_WER"] = None

    results.append(result)


# ============================================================
# 7. SAVE RECEIPT-WISE RESULTS
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "dictionary_settings_results.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print("\nReceipt-wise results saved:", csv_path)


# ============================================================
# 8. CALCULATE SUMMARY
# ============================================================

summary_rows = []

baseline_column = "Default_WER"

for experiment_name in EXPERIMENTS:

    column = experiment_name + "_WER"

    valid_values = df[column].dropna()

    average_wer = valid_values.mean()

    median_wer = valid_values.median()

    if experiment_name == "Default":

        improved = 0
        worsened = 0
        unchanged = len(valid_values)

    else:

        comparison = df[
            [baseline_column, column]
        ].dropna()

        difference = (
            comparison[baseline_column]
            - comparison[column]
        )

        improved = int((difference > 0.000001).sum())

        worsened = int((difference < -0.000001).sum())

        unchanged = int(
            (difference.abs() <= 0.000001).sum()
        )

    summary_rows.append({

        "Method": experiment_name,

        "Average_WER": average_wer,

        "Median_WER": median_wer,

        "Improved_Receipts": improved,

        "Worsened_Receipts": worsened,

        "Unchanged_Receipts": unchanged

    })


summary = pd.DataFrame(summary_rows)

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "dictionary_settings_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("DICTIONARY SETTINGS EXPERIMENT SUMMARY")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n" + "=" * 70)

print(
    "Default baseline average WER:",
    f"{summary.iloc[0]['Average_WER']:.2f}%"
)

print("\nExperiment completed successfully!")

print("Results folder:", OUTPUT_FOLDER)
