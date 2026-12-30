
import json
import re
import pandas as pd

from pathlib import Path
from jiwer import wer

# Receipt IDs
receipt_ids = [
    "X51007846360",
    "X51007846282",
    "X51006912998"
]

annotation_file = Path("Dataset/Raw/test/annotations.jsonl")

enhanced_folder = Path("Output/Preprocessing_Test")

baseline_file = Path(
    "Output/Results/multiple_receipts_ocr_results.csv"
)

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Load ground-truth annotations
annotations = {}

with open(annotation_file, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["key"] in receipt_ids:
            annotations[record["key"]] = " ".join(record["words"])

# Load original baseline results
baseline_df = pd.read_csv(baseline_file)

results = []

for receipt_id in receipt_ids:

    text_file = enhanced_folder / f"{receipt_id}_ocr.txt"

    if not text_file.exists():
        print("Missing OCR output:", text_file)
        continue

    if receipt_id not in annotations:
        print("Missing annotation:", receipt_id)
        continue

    with open(text_file, "r", encoding="utf-8") as file:
        predicted_text = file.read()

    reference = normalize_text(annotations[receipt_id])
    prediction = normalize_text(predicted_text)

    enhanced_wer = wer(reference, prediction) * 100

    baseline_wer = baseline_df.loc[
        baseline_df["Receipt_ID"] == receipt_id,
        "WER_Percentage"
    ].iloc[0]

    results.append({
        "Receipt_ID": receipt_id,
        "Baseline_WER": baseline_wer,
        "Enhanced_WER": round(enhanced_wer, 2),
        "WER_Change": round(baseline_wer - enhanced_wer, 2)
    })

results_df = pd.DataFrame(results)

print("\n========== WER COMPARISON ==========")
print(results_df.to_string(index=False))

if not results_df.empty:
    print("\nAverage Baseline WER:",
          round(results_df["Baseline_WER"].mean(), 2), "%")

    print("Average Enhanced WER:",
          round(results_df["Enhanced_WER"].mean(), 2), "%")

    print("Average WER reduction:",
          round(results_df["WER_Change"].mean(), 2),
          "percentage points")

    output_file = enhanced_folder / "wer_comparison.csv"
    results_df.to_csv(output_file, index=False)

    print("\nComparison saved:", output_file)