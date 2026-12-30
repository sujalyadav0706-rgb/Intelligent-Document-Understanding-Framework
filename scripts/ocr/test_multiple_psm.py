
import cv2
import json
import re
import pytesseract
import pandas as pd

from pathlib import Path
from jiwer import wer

# ==========================================
# 1. PATHS
# ==========================================

dataset_folder = Path("Dataset/Raw/test")
image_folder = dataset_folder / "images"
annotation_file = dataset_folder / "annotations.jsonl"

output_folder = Path("Output/Multiple_PSM_Test")
text_folder = output_folder / "OCR_Text"

text_folder.mkdir(parents=True, exist_ok=True)

TARGET_RECEIPTS = [
    "X51006556806",
    "X51006556865",
    "X51006828199"
]

PSM_MODES = [3, 4, 6, 11, 12]

# ==========================================
# 2. NORMALIZATION
# ==========================================

def normalize_text(text):

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 3. LOAD ANNOTATIONS
# ==========================================

annotations = {}

with open(annotation_file, "r", encoding="utf-8") as file:

    for line in file:

        record = json.loads(line)
        annotations[record["key"]] = record


# ==========================================
# 4. RUN PSM EXPERIMENTS
# ==========================================

results = []

for receipt_id in TARGET_RECEIPTS:

    print("\nProcessing:", receipt_id)

    image_path = image_folder / f"{receipt_id}.jpg"

    image = cv2.imread(str(image_path))

    if image is None or receipt_id not in annotations:

        print("Image or annotation missing.")
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    reference_text = " ".join(
        annotations[receipt_id]["words"]
    )

    reference = normalize_text(reference_text)

    receipt_folder = text_folder / receipt_id
    receipt_folder.mkdir(parents=True, exist_ok=True)

    for psm in PSM_MODES:

        config = f"--psm {psm}"

        predicted_text = pytesseract.image_to_string(
            gray,
            lang="eng",
            config=config
        )

        prediction = normalize_text(predicted_text)

        error_rate = wer(
            reference,
            prediction
        ) * 100

        results.append({
            "Receipt_ID": receipt_id,
            "PSM": psm,
            "WER": round(error_rate, 2)
        })

        output_file = receipt_folder / f"psm_{psm}.txt"

        with open(output_file, "w", encoding="utf-8") as file:

            file.write(f"Receipt: {receipt_id}\n")
            file.write(f"PSM: {psm}\n")
            file.write(f"WER: {error_rate:.2f}%\n\n")

            file.write("GROUND TRUTH\n")
            file.write("=" * 50 + "\n")
            file.write(reference_text + "\n\n")

            file.write("OCR OUTPUT\n")
            file.write("=" * 50 + "\n")
            file.write(predicted_text)

        print(f"PSM {psm}: {error_rate:.2f}%")


# ==========================================
# 5. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError("No results generated.")

pivot_df = results_df.pivot(
    index="Receipt_ID",
    columns="PSM",
    values="WER"
).reset_index()

pivot_df.to_csv(
    output_folder / "psm_comparison.csv",
    index=False
)

print("\n========== PSM COMPARISON ==========")
print(pivot_df.to_string(index=False))

print("\nAverage WER by PSM:")

print(
    results_df.groupby("PSM")["WER"]
    .mean()
    .sort_values()
    .round(2)
    .to_string()
)

print("\nResults saved:", output_folder)
