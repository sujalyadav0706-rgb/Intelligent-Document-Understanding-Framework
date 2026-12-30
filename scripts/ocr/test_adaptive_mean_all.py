
import os
import re
import json
import cv2
import pandas as pd
import pytesseract

from jiwer import wer


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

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
    "Adaptive_Mean_All"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Adaptive Mean settings used in the five-receipt experiment
BLOCK_SIZE = 31
CONSTANT_C = 10


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 3. WORD ERROR RATE
# ============================================================

def calculate_wer(reference, prediction):

    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    if not reference:
        return 0.0

    return wer(reference, prediction) * 100


# ============================================================
# 4. LOAD ANNOTATIONS
# ============================================================

def load_annotations():

    annotations = {}

    print("\nLoading annotations...")

    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            receipt_id = None

            # Search common annotation fields
            for field in [
                "id",
                "filename",
                "image",
                "file_name"
            ]:

                value = record.get(field)

                if value:

                    match = re.search(
                        r"X\d{11}",
                        str(value)
                    )

                    if match:
                        receipt_id = match.group(0)
                        break

            # Fallback: search other string values
            if receipt_id is None:

                for value in record.values():

                    if isinstance(value, str):

                        match = re.search(
                            r"X\d{11}",
                            value
                        )

                        if match:
                            receipt_id = match.group(0)
                            break

            if receipt_id is None:
                continue

            words = record.get("words", [])

            if isinstance(words, list):

                reference = " ".join(
                    str(word) for word in words
                )

            else:

                reference = str(words)

            annotations[receipt_id] = reference

    print("Annotations loaded:", len(annotations))

    return annotations


# ============================================================
# 5. FIND RECEIPT IMAGES
# ============================================================

def find_image_files():

    image_files = {}

    supported_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp"
    ]

    for filename in os.listdir(IMAGE_DIR):

        name, extension = os.path.splitext(filename)

        if extension.lower() in supported_extensions:

            image_files[name.upper()] = os.path.join(
                IMAGE_DIR,
                filename
            )

    return image_files


# ============================================================
# 6. ADAPTIVE MEAN THRESHOLDING
# ============================================================

def apply_adaptive_mean(gray):

    """
    Adaptive Mean Thresholding:

    Calculates a local threshold using the mean
    intensity of neighbouring pixels.

    BLOCK_SIZE = 31
    C = 10

    These settings match the five-receipt experiment.
    """

    result = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        BLOCK_SIZE,
        CONSTANT_C
    )

    return result


# ============================================================
# 7. OCR PROCESSING
# ============================================================

def perform_ocr(image, psm=None):

    if psm is None:

        config = ""

    else:

        config = f"--psm {psm}"

    prediction = pytesseract.image_to_string(
        image,
        lang="eng",
        config=config
    )

    return prediction


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    print("\n==========================================")
    print("ADAPTIVE MEAN OCR - FULL DATASET EXPERIMENT")
    print("==========================================")

    annotations = load_annotations()

    image_files = find_image_files()

    print("Images found:", len(image_files))

    receipt_ids = sorted(
        set(annotations.keys()).intersection(
            set(image_files.keys())
        )
    )

    print("Receipts available for evaluation:", len(receipt_ids))

    if not receipt_ids:

        print("No matching receipt images and annotations found.")
        return

    results = []

    # ========================================================
    # PROCESS EVERY RECEIPT
    # ========================================================

    for index, receipt_id in enumerate(receipt_ids, start=1):

        print("\n------------------------------------------")

        print(
            f"Processing {index}/{len(receipt_ids)}: "
            f"{receipt_id}"
        )

        print("------------------------------------------")

        image_path = image_files[receipt_id]

        reference = annotations[receipt_id]

        # Read original image
        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:

            print("WARNING: Could not read image. Skipping.")

            continue

        # Convert to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # A. ORIGINAL GRAYSCALE - DEFAULT OCR
        # ----------------------------------------------------

        prediction_default = perform_ocr(
            gray,
            psm=None
        )

        wer_default = calculate_wer(
            reference,
            prediction_default
        )

        # ----------------------------------------------------
        # B. ORIGINAL GRAYSCALE - PSM 6
        # ----------------------------------------------------

        prediction_psm6 = perform_ocr(
            gray,
            psm=6
        )

        wer_psm6 = calculate_wer(
            reference,
            prediction_psm6
        )

        # ----------------------------------------------------
        # C. ADAPTIVE MEAN - PSM 6
        # ----------------------------------------------------

        adaptive_image = apply_adaptive_mean(gray)

        prediction_adaptive = perform_ocr(
            adaptive_image,
            psm=6
        )

        wer_adaptive = calculate_wer(
            reference,
            prediction_adaptive
        )

        # ----------------------------------------------------
        # D. CALCULATE IMPROVEMENT
        # ----------------------------------------------------

        # Positive value means Adaptive Mean is better
        improvement = wer_psm6 - wer_adaptive

        # Print results
        print(
            "Grayscale Default:",
            round(wer_default, 2),
            "%"
        )

        print(
            "Grayscale PSM6:",
            round(wer_psm6, 2),
            "%"
        )

        print(
            "Adaptive Mean PSM6:",
            round(wer_adaptive, 2),
            "%"
        )

        print(
            "WER Improvement:",
            round(improvement, 2),
            "percentage points"
        )

        # ----------------------------------------------------
        # E. SAVE RESULTS
        # ----------------------------------------------------

        results.append({

            "Receipt_ID": receipt_id,

            "Baseline_Default_WER": round(
                wer_default, 2
            ),

            "PSM6_WER": round(
                wer_psm6, 2
            ),

            "Adaptive_Mean_WER": round(
                wer_adaptive, 2
            ),

            "WER_Improvement": round(
                improvement, 2
            )

        })

        # Progress
        print(
            f"Completed: {index}/{len(receipt_ids)}"
        )

    # ========================================================
    # 9. CREATE RESULTS DATAFRAME
    # ========================================================

    if not results:

        print("\nNo results were generated.")
        return

    df = pd.DataFrame(results)

    # ========================================================
    # 10. CALCULATE SUMMARY STATISTICS
    # ========================================================

    baseline_average = df[
        "Baseline_Default_WER"
    ].mean()

    psm6_average = df[
        "PSM6_WER"
    ].mean()

    adaptive_average = df[
        "Adaptive_Mean_WER"
    ].mean()

    average_improvement = (
        psm6_average - adaptive_average
    )

    improved = (
        df["WER_Improvement"] > 0.000001
    ).sum()

    worsened = (
        df["WER_Improvement"] < -0.000001
    ).sum()

    unchanged = (
        len(df) - improved - worsened
    )

    # ========================================================
    # 11. PRINT FINAL RESULTS
    # ========================================================

    print("\n==========================================")
    print("FINAL FULL DATASET RESULTS")
    print("==========================================")

    print("Total receipts evaluated:", len(df))

    print(
        "\nBaseline Default Average WER:",
        round(baseline_average, 2),
        "%"
    )

    print(
        "Grayscale PSM6 Average WER:",
        round(psm6_average, 2),
        "%"
    )

    print(
        "Adaptive Mean PSM6 Average WER:",
        round(adaptive_average, 2),
        "%"
    )

    print(
        "\nAverage WER reduction:",
        round(average_improvement, 2),
        "percentage points"
    )

    print("\nComparison against Grayscale PSM6:")

    print("Improved:", improved)

    print("Worsened:", worsened)

    print("Unchanged:", unchanged)

    # ========================================================
    # 12. SAVE CSV
    # ========================================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "adaptive_mean_all_receipts_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # ========================================================
    # 13. SAVE SUMMARY REPORT
    # ========================================================

    summary_path = os.path.join(
        OUTPUT_DIR,
        "adaptive_mean_all_receipts_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "ADAPTIVE MEAN OCR FULL DATASET EXPERIMENT\n"
        )

        file.write(
            "==========================================\n\n"
        )

        file.write(
            f"Receipts evaluated: {len(df)}\n\n"
        )

        file.write(
            f"Baseline Default Average WER: "
            f"{baseline_average:.2f}%\n"
        )

        file.write(
            f"Grayscale PSM6 Average WER: "
            f"{psm6_average:.2f}%\n"
        )

        file.write(
            f"Adaptive Mean PSM6 Average WER: "
            f"{adaptive_average:.2f}%\n"
        )

        file.write(
            f"Average WER reduction: "
            f"{average_improvement:.2f} percentage points\n\n"
        )

        file.write(
            "Comparison against Grayscale PSM6:\n"
        )

        file.write(f"Improved: {improved}\n")

        file.write(f"Worsened: {worsened}\n")

        file.write(f"Unchanged: {unchanged}\n")

        file.write("\n\nDETAILED RECEIPT RESULTS\n")

        file.write(
            df.to_string(index=False)
        )

    # ========================================================
    # 14. FINAL MESSAGE
    # ========================================================

    print("\n==========================================")
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("==========================================")

    print("\nCSV saved:")
    print(csv_path)

    print("\nSummary saved:")
    print(summary_path)

    print("\nOutput folder:")
    print(OUTPUT_DIR)


# ============================================================
# 15. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
