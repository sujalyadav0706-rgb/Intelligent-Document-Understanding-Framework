
import json
import re
from pathlib import Path
from jiwer import wer

# 1. Define file paths
annotation_path = Path(
    "Dataset/Raw/train/annotations.jsonl"
)

ocr_path = Path(
    "Output/Results/extracted_text.txt"
)

receipt_id = "X00016469612"

# 2. Load ground-truth annotation
with open(annotation_path, "r", encoding="utf-8") as file:

    for line in file:
        record = json.loads(line)

        if record["key"] == receipt_id:
            reference_text = " ".join(record["words"])
            break
    else:
        raise ValueError("Receipt annotation not found!")

# 3. Load OCR output
with open(ocr_path, "r", encoding="utf-8") as file:
    predicted_text = file.read()

# 4. Normalize both texts
def normalize_text(text):

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

reference = normalize_text(reference_text)
prediction = normalize_text(predicted_text)

# 5. Calculate WER
error_rate = wer(reference, prediction)

# 6. Display results
print("\n========== OCR EVALUATION ==========")

print("\nGROUND TRUTH:")
print(reference_text)

print("\nOCR PREDICTION:")
print(predicted_text)

print("\nWORD ERROR RATE:", round(error_rate * 100, 2), "%")

print("WORD ACCURACY (1 - WER):",
      round((1 - error_rate) * 100, 2), "%")