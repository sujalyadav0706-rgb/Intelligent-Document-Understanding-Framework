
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

output_folder = Path("Output/PSM_Preprocessing_Test")
text_folder = output_folder / "OCR_Text"

text_folder.mkdir(parents=True, exist_ok=True)

TARGET_RECEIPTS = [
    "X51006556806",
    "X51006556865",
    "X51006828199"
]

# ==========================================
# 2. NORMALIZATION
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

annotations = {}

with open(
    annotation_file,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        record = json.loads(line)
        annotations[record["key"]] = record

# ==========================================
# 5. OCR CONFIGURATIONS
# ==========================================

configurations = {

    "A_Grayscale_Default": {
        "image": "gray",
        "config": ""
    },

    "B_Grayscale_PSM6": {
        "image": "gray",
        "config": "--psm 6"
    },

    "C_Enhanced_Default": {
        "image": "enhanced",
        "config": ""
    },

    "D_Enhanced_PSM6": {
        "image": "enhanced",
        "config": "--psm 6"
    }
}

# ==========================================
# 6. RUN EXPERIMENTS
# ==========================================

results = []

for receipt_id in TARGET_RECEIPTS:

    print("\nProcessing:", receipt_id)

    image_path = image_folder / f"{receipt_id}.jpg"

    image = cv2.imread(str(image_path))

    if image is None:

        print("Image missing:", receipt_id)
        continue

    if receipt_id not in annotations:

        print("Annotation missing:", receipt_id)
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    enhanced = preprocess_image(image)

    reference_text = " ".join(
        annotations[receipt_id]["words"]
    )

    reference = normalize_text(reference_text)

    receipt_folder = text_folder / receipt_id
    receipt_folder.mkdir(parents=True, exist_ok=True)

    for test_name, settings in configurations.items():

        selected_image = (
            gray
            if settings["image"] == "gray"
            else enhanced
        )

        predicted_text = pytesseract.image_to_string(
            selected_image,
            lang="eng",
            config=settings["config"]
        )

        prediction = normalize_text(predicted_text)

        error_rate = wer(
            reference,
            prediction
        ) * 100

        results.append({

            "Receipt_ID": receipt_id,
            "Test": test_name,
            "WER": round(error_rate, 2)

        })

        # Save OCR output
        output_file = receipt_folder / f"{test_name}.txt"

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write("RECEIPT: " + receipt_id + "\n")
            file.write("TEST: " + test_name + "\n")
            file.write("WER: " + str(round(error_rate, 2)) + "%\n")
            file.write("\nGROUND TRUTH\n")
            file.write("=" * 50 + "\n")
            file.write(reference_text + "\n\n")
            file.write("OCR OUTPUT\n")
            file.write("=" * 50 + "\n")
            file.write(predicted_text)

        print(
            f"{test_name}: {error_rate:.2f}%"
        )

# ==========================================
# 7. SAVE COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError("No experiment results generated.")

pivot_df = results_df.pivot(
    index="Receipt_ID",
    columns="Test",
    values="WER"
).reset_index()

csv_path = output_folder / "psm_preprocessing_comparison.csv"

results_df.to_csv(
    output_folder / "individual_test_results.csv",
    index=False
)

pivot_df.to_csv(
    csv_path,
    index=False
)

# ==========================================
# 8. AVERAGE RESULTS
# ==========================================

print("\n")
print("=" * 70)
print("PSM AND PREPROCESSING EXPERIMENT RESULTS")
print("=" * 70)

print(pivot_df.to_string(index=False))

print("\nAVERAGE WER FOR EACH TEST")

print(
    results_df.groupby("Test")["WER"]
    .mean()
    .round(2)
    .sort_values()
    .to_string()
)

print("\nResults saved:", csv_path)
print("OCR text saved:", text_folder)

print("\nExperiment completed!")