
import os
import re
import json
import cv2
import pandas as pd
import pytesseract

from jiwer import wer


# ============================================================
# 1. CONFIGURATION
# ============================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_FOLDER = "Dataset/Raw/test/images"

ANNOTATION_FILE = (
    "Dataset/Raw/test/annotations.jsonl"
)

OUTPUT_FOLDER = (
    "Output/PSM6_All/Adaptive_Gaussian_All"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

BLOCK_SIZE = 31
C_VALUE = 10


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

print("\n" + "=" * 65)
print("ADAPTIVE GAUSSIAN FULL DATASET EXPERIMENT")
print("=" * 65)

print("\nLoading annotations...")

annotations = {}

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if not line.strip():
            continue

        record = json.loads(line)

        # SROIE annotation uses 'key' as receipt ID
        receipt_id = record.get("key")

        if receipt_id is None:
            raise ValueError(
                "Could not find receipt ID in annotation: "
                + str(record.keys())
            )

        receipt_id = os.path.splitext(
            os.path.basename(str(receipt_id))
        )[0]

        words = record.get("words")

        if not isinstance(words, list):
            raise ValueError(
                f"Missing or invalid words for {receipt_id}"
            )

        reference_text = " ".join(
            str(word) for word in words
        )

        annotations[receipt_id] = reference_text


print("Annotations loaded:", len(annotations))


# ============================================================
# 4. FIND RECEIPT IMAGES
# ============================================================

print("\nFinding receipt images...")

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff"
}

image_paths = {}

for filename in os.listdir(IMAGE_FOLDER):

    name, extension = os.path.splitext(filename)

    if extension.lower() in image_extensions:

        image_paths[name] = os.path.join(
            IMAGE_FOLDER,
            filename
        )


matched_ids = sorted(
    set(annotations.keys()) & set(image_paths.keys())
)

print("Available receipt images:", len(image_paths))
print("Matched receipts:", len(matched_ids))

if not matched_ids:
    raise ValueError(
        "No matching images and annotations found. "
        "Check receipt ID formats."
    )


# ============================================================
# 5. PROCESS EACH RECEIPT
# ============================================================

results = []

print("\nStarting OCR evaluation...\n")

for index, receipt_id in enumerate(
    matched_ids,
    start=1
):

    print(
        f"[{index}/{len(matched_ids)}] "
        f"Processing: {receipt_id}"
    )

    image_path = image_paths[receipt_id]

    image = cv2.imread(image_path)

    if image is None:

        print("WARNING: Could not read image. Skipping.")

        continue

    # --------------------------------------------------------
    # A. GRAYSCALE
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # B. DEFAULT GRAYSCALE OCR
    # --------------------------------------------------------

    default_text = pytesseract.image_to_string(
        gray,
        lang="eng"
    )

    # --------------------------------------------------------
    # C. GRAYSCALE PSM6 OCR
    # --------------------------------------------------------

    psm6_text = pytesseract.image_to_string(
        gray,
        lang="eng",
        config="--psm 6"
    )

    # --------------------------------------------------------
    # D. ADAPTIVE GAUSSIAN THRESHOLDING
    # --------------------------------------------------------

    adaptive_gaussian = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        BLOCK_SIZE,
        C_VALUE
    )

    # --------------------------------------------------------
    # E. ADAPTIVE GAUSSIAN OCR WITH PSM6
    # --------------------------------------------------------

    gaussian_text = pytesseract.image_to_string(
        adaptive_gaussian,
        lang="eng",
        config="--psm 6"
    )

    # --------------------------------------------------------
    # F. CALCULATE WER
    # --------------------------------------------------------

    reference_text = annotations[receipt_id]

    reference_normalized = normalize_text(
        reference_text
    )

    default_normalized = normalize_text(
        default_text
    )

    psm6_normalized = normalize_text(
        psm6_text
    )

    gaussian_normalized = normalize_text(
        gaussian_text
    )

    default_wer = wer(
        reference_normalized,
        default_normalized
    ) * 100

    psm6_wer = wer(
        reference_normalized,
        psm6_normalized
    ) * 100

    gaussian_wer = wer(
        reference_normalized,
        gaussian_normalized
    ) * 100

    improvement = psm6_wer - gaussian_wer

    # --------------------------------------------------------
    # G. STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "Receipt_ID": receipt_id,

        "Baseline_Default_WER": round(
            default_wer, 2
        ),

        "PSM6_WER": round(
            psm6_wer, 2
        ),

        "Adaptive_Gaussian_WER": round(
            gaussian_wer, 2
        ),

        "WER_Improvement": round(
            improvement, 2
        )

    })

    print(
        f"Default: {default_wer:.2f}% | "
        f"PSM6: {psm6_wer:.2f}% | "
        f"Gaussian: {gaussian_wer:.2f}%"
    )


# ============================================================
# 6. CREATE RESULTS DATAFRAME
# ============================================================

df = pd.DataFrame(results)

if df.empty:

    raise ValueError(
        "No OCR results were generated."
    )


# ============================================================
# 7. SAVE INDIVIDUAL RECEIPT RESULTS
# ============================================================

results_path = os.path.join(
    OUTPUT_FOLDER,
    "adaptive_gaussian_all_receipts_results.csv"
)

df.to_csv(
    results_path,
    index=False
)

print("\nIndividual receipt results saved.")


# ============================================================
# 8. CALCULATE SUMMARY STATISTICS
# ============================================================

total = len(df)

improved = (
    df["WER_Improvement"] > 0
).sum()

worsened = (
    df["WER_Improvement"] < 0
).sum()

unchanged = (
    df["WER_Improvement"] == 0
).sum()

average_default = df[
    "Baseline_Default_WER"
].mean()

average_psm6 = df[
    "PSM6_WER"
].mean()

average_gaussian = df[
    "Adaptive_Gaussian_WER"
].mean()

average_improvement = df[
    "WER_Improvement"
].mean()


# ============================================================
# 9. GENERATE SUMMARY REPORT
# ============================================================

summary = f"""
=================================================================
ADAPTIVE GAUSSIAN FULL DATASET EXPERIMENT
=================================================================

DATASET INFORMATION
-----------------------------------------------------------------
Total receipts evaluated: {total}

THRESHOLDING PARAMETERS
-----------------------------------------------------------------
Method: Adaptive Gaussian Thresholding
Block Size: {BLOCK_SIZE}
C Value: {C_VALUE}
OCR Page Segmentation Mode: PSM 6

AVERAGE WORD ERROR RATE
-----------------------------------------------------------------
Default Grayscale WER: {average_default:.2f}%
Grayscale PSM6 WER: {average_psm6:.2f}%
Adaptive Gaussian PSM6 WER: {average_gaussian:.2f}%

COMPARISON WITH GRAYSCALE PSM6
-----------------------------------------------------------------
Average WER improvement: {average_improvement:.2f} percentage points

Improved receipts: {improved}
Worsened receipts: {worsened}
Unchanged receipts: {unchanged}

PERCENTAGE DISTRIBUTION
-----------------------------------------------------------------
Improved: {improved / total * 100:.2f}%
Worsened: {worsened / total * 100:.2f}%
Unchanged: {unchanged / total * 100:.2f}%

WER DISTRIBUTION
-----------------------------------------------------------------
PSM6 Median WER: {df['PSM6_WER'].median():.2f}%
Gaussian Median WER: {df['Adaptive_Gaussian_WER'].median():.2f}%

PSM6 Minimum WER: {df['PSM6_WER'].min():.2f}%
PSM6 Maximum WER: {df['PSM6_WER'].max():.2f}%

Gaussian Minimum WER: {df['Adaptive_Gaussian_WER'].min():.2f}%
Gaussian Maximum WER: {df['Adaptive_Gaussian_WER'].max():.2f}%

=================================================================
"""

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "adaptive_gaussian_evaluation_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(summary)


# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL EXPERIMENT RESULTS")
print("=" * 65)

print(summary)

print("\nTOP 10 MOST IMPROVED RECEIPTS")

print(
    df.sort_values(
        "WER_Improvement",
        ascending=False
    )[
        [
            "Receipt_ID",
            "PSM6_WER",
            "Adaptive_Gaussian_WER",
            "WER_Improvement"
        ]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 MOST WORSENED RECEIPTS")

print(
    df.sort_values(
        "WER_Improvement",
        ascending=True
    )[
        [
            "Receipt_ID",
            "PSM6_WER",
            "Adaptive_Gaussian_WER",
            "WER_Improvement"
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("ADAPTIVE GAUSSIAN EXPERIMENT COMPLETED!")
print("=" * 65)

print("\nResults saved in:")
print(OUTPUT_FOLDER)

print("\nGenerated files:")
print("- adaptive_gaussian_all_receipts_results.csv")
print("- adaptive_gaussian_evaluation_summary.txt")

print("\nAll results saved successfully!")
