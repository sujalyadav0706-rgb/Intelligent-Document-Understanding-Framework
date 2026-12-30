
import cv2
import json
import re
import pytesseract
from pathlib import Path
from jiwer import wer
import pandas as pd

# 1. Define paths
image_path = Path("Dataset/Raw/train/images/X00016469612.jpg")
annotation_path = Path("Dataset/Raw/train/annotations.jsonl")

output_folder = Path("Output/Results")
output_folder.mkdir(parents=True, exist_ok=True)

# 2. Load the image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Receipt image not found!")

# Convert BGR to RGB for original image OCR
original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 3. Generate preprocessing versions
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

denoised = cv2.GaussianBlur(
    gray, (5, 5), 0
)

threshold = cv2.adaptiveThreshold(
    denoised,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    10
)

images = {
    "Original": original,
    "Grayscale": gray,
    "Gaussian Blur": denoised,
    "Adaptive Threshold": threshold
}

# 4. Load ground-truth words
receipt_id = "X00016469612"
reference_text = None

with open(annotation_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["key"] == receipt_id:
            reference_text = " ".join(record["words"])
            break

if reference_text is None:
    raise ValueError("Ground-truth annotation not found!")

# 5. Normalize text
def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

reference = normalize_text(reference_text)

# 6. Run OCR and calculate WER
results = []

for method, processed_image in images.items():

    prediction = pytesseract.image_to_string(
        processed_image,
        lang="eng"
    )

    normalized_prediction = normalize_text(prediction)

    error_rate = wer(reference, normalized_prediction)

    results.append({
        "Method": method,
        "WER (%)": round(error_rate * 100, 2)
    })

    # Save individual OCR output
    output_file = output_folder / (
        method.lower().replace(" ", "_") + "_ocr.txt"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(prediction)

# 7. Display comparison
results_df = pd.DataFrame(results)

print("\n========== PREPROCESSING COMPARISON ==========")
print(results_df.to_string(index=False))

# 8. Identify the lowest WER
best_result = results_df.loc[
    results_df["WER (%)"].idxmin()
]

print("\nBest result for this receipt:")
print(best_result["Method"])
print("WER:", best_result["WER (%)"], "%")

# 9. Save comparison results
results_df.to_csv(
    output_folder / "preprocessing_comparison.csv",
    index=False
)

print("\nComparison completed successfully!")
print("Results saved in Output/Results/")
