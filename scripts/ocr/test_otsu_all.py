
import os
import re
import json
import cv2
import pandas as pd
import pytesseract

from jiwer import wer

# =========================================================
# 1. CONFIGURATION
# =========================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

IMAGE_FOLDER = "Dataset/Raw/test/images"

ANNOTATION_FILE = (
    "Dataset/Raw/test/annotations.jsonl"
)

OUTPUT_FOLDER = (
    "Output/PSM6_All/Otsu_All"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =========================================================
# 2. TEXT NORMALIZATION
# =========================================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# 3. CALCULATE WER
# =========================================================

def calculate_wer(reference, prediction):

    reference = normalize_text(reference)

    prediction = normalize_text(prediction)

    if not reference:
        return 0.0

    return wer(reference, prediction) * 100


# =========================================================
# 4. LOAD ANNOTATIONS
# =========================================================

print("\nLoading annotations...")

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


# =========================================================
# 5. FIND IMAGE FILES
# =========================================================

image_files = {}

for filename in os.listdir(IMAGE_FOLDER):

    extension = os.path.splitext(filename)[1].lower()

    if extension in [".jpg", ".jpeg", ".png", ".bmp"]:

        receipt_id = os.path.splitext(filename)[0]

        image_files[receipt_id] = filename


# =========================================================
# 6. PREPARE RESULTS
# =========================================================

results = []

total = len(annotations)

processed = 0

failed = 0

print("\nStarting Otsu full-dataset experiment...")

print("=" * 65)


# =========================================================
# 7. PROCESS EACH RECEIPT
# =========================================================

for index, record in enumerate(annotations, start=1):

    receipt_id = record.get("key")

    if not receipt_id:

        failed += 1

        print("Skipping annotation without receipt key.")

        continue

    receipt_id = os.path.splitext(
        os.path.basename(str(receipt_id))
    )[0]

    if receipt_id not in image_files:

        failed += 1

        print(f"Image not found: {receipt_id}")

        continue

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_files[receipt_id]
    )

    image = cv2.imread(image_path)

    if image is None:

        failed += 1

        print(f"Could not read image: {receipt_id}")

        continue

    try:

        # -------------------------------------------------
        # REFERENCE TEXT
        # -------------------------------------------------

        reference_text = " ".join(record["words"])

        # -------------------------------------------------
        # GRAYSCALE
        # -------------------------------------------------

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # -------------------------------------------------
        # METHOD A: DEFAULT GRAYSCALE OCR
        # -------------------------------------------------

        default_text = pytesseract.image_to_string(
            gray,
            lang="eng"
        )

        default_wer = calculate_wer(
            reference_text,
            default_text
        )

        # -------------------------------------------------
        # METHOD B: GRAYSCALE PSM6
        # -------------------------------------------------

        psm6_text = pytesseract.image_to_string(
            gray,
            lang="eng",
            config="--psm 6"
        )

        psm6_wer = calculate_wer(
            reference_text,
            psm6_text
        )

        # -------------------------------------------------
        # METHOD C: OTSU THRESHOLDING + PSM6
        # -------------------------------------------------

        _, otsu_image = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        otsu_text = pytesseract.image_to_string(
            otsu_image,
            lang="eng",
            config="--psm 6"
        )

        otsu_wer = calculate_wer(
            reference_text,
            otsu_text
        )

        # -------------------------------------------------
        # IMPROVEMENT
        # -------------------------------------------------

        improvement = psm6_wer - otsu_wer

        results.append({

            "Receipt_ID": receipt_id,

            "Baseline_Default_WER": round(
                default_wer, 2
            ),

            "PSM6_WER": round(
                psm6_wer, 2
            ),

            "Otsu_WER": round(
                otsu_wer, 2
            ),

            "WER_Improvement": round(
                improvement, 2
            )

        })

        processed += 1

        if processed % 25 == 0:

            print(
                f"Processed {processed}/{total} receipts..."
            )

    except Exception as error:

        failed += 1

        print(
            f"Error processing {receipt_id}: {error}"
        )


# =========================================================
# 8. CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(results)

if df.empty:

    raise ValueError(
        "No receipts were successfully processed."
    )


# =========================================================
# 9. CALCULATE SUMMARY
# =========================================================

baseline_avg = df[
    "Baseline_Default_WER"
].mean()

psm6_avg = df[
    "PSM6_WER"
].mean()

otsu_avg = df[
    "Otsu_WER"
].mean()

average_improvement = (
    df["WER_Improvement"].mean()
)

improved = (
    df["WER_Improvement"] > 0
).sum()

worsened = (
    df["WER_Improvement"] < 0
).sum()

unchanged = (
    df["WER_Improvement"] == 0
).sum()

total_processed = len(df)


# =========================================================
# 10. SAVE INDIVIDUAL RECEIPT RESULTS
# =========================================================

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "otsu_all_receipts_results.csv"
)

df.to_csv(
    csv_path,
    index=False
)


# =========================================================
# 11. SAVE SUMMARY REPORT
# =========================================================

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "otsu_evaluation_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("=" * 65 + "\n")

    file.write(
        "FULL DATASET OTSU THRESHOLDING EXPERIMENT\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write("DATASET INFORMATION\n")

    file.write("-" * 65 + "\n")

    file.write(
        f"Total annotations: {total}\n"
    )

    file.write(
        f"Successfully processed: {total_processed}\n"
    )

    file.write(
        f"Failed or skipped: {failed}\n\n"
    )

    file.write("THRESHOLDING PARAMETERS\n")

    file.write("-" * 65 + "\n")

    file.write("Method: Otsu Thresholding\n")

    file.write("OCR: Tesseract English\n")

    file.write("PSM: 6\n\n")

    file.write("AVERAGE WORD ERROR RATE\n")

    file.write("-" * 65 + "\n")

    file.write(
        f"Default Grayscale WER: {baseline_avg:.2f}%\n"
    )

    file.write(
        f"Grayscale PSM6 WER: {psm6_avg:.2f}%\n"
    )

    file.write(
        f"Otsu PSM6 WER: {otsu_avg:.2f}%\n\n"
    )

    file.write("COMPARISON WITH GRAYSCALE PSM6\n")

    file.write("-" * 65 + "\n")

    file.write(
        f"Average WER improvement: "
        f"{average_improvement:+.2f} percentage points\n"
    )

    file.write(
        f"Improved receipts: {improved}\n"
    )

    file.write(
        f"Worsened receipts: {worsened}\n"
    )

    file.write(
        f"Unchanged receipts: {unchanged}\n\n"
    )

    file.write("WER DISTRIBUTION\n")

    file.write("-" * 65 + "\n")

    file.write(
        f"PSM6 Median: {df['PSM6_WER'].median():.2f}%\n"
    )

    file.write(
        f"Otsu Median: {df['Otsu_WER'].median():.2f}%\n"
    )

    file.write(
        f"PSM6 Minimum: {df['PSM6_WER'].min():.2f}%\n"
    )

    file.write(
        f"Otsu Minimum: {df['Otsu_WER'].min():.2f}%\n"
    )

    file.write(
        f"PSM6 Maximum: {df['PSM6_WER'].max():.2f}%\n"
    )

    file.write(
        f"Otsu Maximum: {df['Otsu_WER'].max():.2f}%\n"
    )


# =========================================================
# 12. DISPLAY FINAL RESULTS
# =========================================================

print("\n" + "=" * 65)

print("FINAL EXPERIMENT RESULTS")

print("=" * 65)

print("\nDATASET INFORMATION")

print("-" * 65)

print("Total annotations:", total)

print("Successfully processed:", total_processed)

print("Failed or skipped:", failed)

print("\nAVERAGE WORD ERROR RATE")

print("-" * 65)

print(f"Default Grayscale WER: {baseline_avg:.2f}%")

print(f"Grayscale PSM6 WER: {psm6_avg:.2f}%")

print(f"Otsu PSM6 WER: {otsu_avg:.2f}%")

print("\nCOMPARISON WITH GRAYSCALE PSM6")

print("-" * 65)

print(
    f"Average WER improvement: "
    f"{average_improvement:+.2f} percentage points"
)

print("Improved receipts:", improved)

print("Worsened receipts:", worsened)

print("Unchanged receipts:", unchanged)

print("\nPERCENTAGE DISTRIBUTION")

print("-" * 65)

print(
    f"Improved: {improved / total_processed * 100:.2f}%"
)

print(
    f"Worsened: {worsened / total_processed * 100:.2f}%"
)

print(
    f"Unchanged: {unchanged / total_processed * 100:.2f}%"
)

print("\nTOP 10 MOST IMPROVED RECEIPTS")

print(
    df.sort_values(
        "WER_Improvement",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nTOP 10 MOST WORSENED RECEIPTS")

print(
    df.sort_values(
        "WER_Improvement",
        ascending=True
    ).head(10).to_string(index=False)
)

print("\n" + "=" * 65)

print("OTSU EXPERIMENT COMPLETED!")

print("=" * 65)

print("\nResults saved in:", OUTPUT_FOLDER)

print("CSV:", csv_path)

print("Summary:", summary_path)
