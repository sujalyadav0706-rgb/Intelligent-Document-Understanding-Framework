
import os
import re
import json
import cv2
import pandas as pd
import pytesseract

from jiwer import wer


# ============================================================
# 1. PROJECT SETTINGS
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
    "Thresholding_Experiment"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SELECTED_RECEIPTS = [
    "X51005663309",
    "X51006619782",
    "X51005361906",
    "X51007846360",
    "X51007103597"
]

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 3. WER CALCULATION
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

            # Check common annotation fields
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

            # Search other string values if needed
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
# 5. FIND RECEIPT IMAGE
# ============================================================

def find_receipt_image(receipt_id):

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp"
    ]

    for extension in extensions:

        path = os.path.join(
            IMAGE_DIR,
            receipt_id + extension
        )

        if os.path.exists(path):
            return path

    # Case-insensitive fallback
    for filename in os.listdir(IMAGE_DIR):

        name, extension = os.path.splitext(filename)

        if (
            name.lower() == receipt_id.lower()
            and extension.lower() in extensions
        ):

            return os.path.join(IMAGE_DIR, filename)

    return None


# ============================================================
# 6. IMAGE PREPROCESSING METHODS
# ============================================================

def apply_otsu_threshold(gray):

    """
    Otsu automatically selects a threshold value
    to separate foreground and background pixels.
    """

    _, result = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return result


def apply_adaptive_gaussian(gray):

    """
    Adaptive Gaussian thresholding calculates
    local thresholds using a Gaussian-weighted
    neighbourhood.
    """

    result = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return result


def apply_adaptive_mean(gray):

    """
    Adaptive Mean thresholding calculates
    local thresholds using the neighbourhood mean.
    """

    result = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return result


# ============================================================
# 7. OCR FUNCTION
# ============================================================

def perform_ocr(image):

    text = pytesseract.image_to_string(
        image,
        lang="eng",
        config="--psm 6"
    )

    return text


# ============================================================
# 8. SAVE PREPROCESSED IMAGES
# ============================================================

def save_image(receipt_id, method_name, image):

    filename = (
        f"{receipt_id}_{method_name}.jpg"
    )

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    cv2.imwrite(path, image)


# ============================================================
# 9. MAIN EXPERIMENT
# ============================================================

def main():

    print("\n========================================")
    print("OCR THRESHOLDING EXPERIMENT")
    print("========================================")

    annotations = load_annotations()

    results = []

    for receipt_id in SELECTED_RECEIPTS:

        print("\n----------------------------------------")
        print("Processing:", receipt_id)
        print("----------------------------------------")

        # Find receipt image
        image_path = find_receipt_image(receipt_id)

        if image_path is None:

            print("Image not found!")
            continue

        # Find reference text
        reference = annotations.get(receipt_id)

        if reference is None:

            print("Annotation not found!")
            continue

        # Read original image
        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:

            print("Unable to read image!")
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # A. GRAYSCALE + PSM6
        # ----------------------------------------------------

        prediction_a = perform_ocr(gray)

        wer_a = calculate_wer(
            reference,
            prediction_a
        )

        print(
            "A - Grayscale PSM6:",
            round(wer_a, 2),
            "%"
        )

        # ----------------------------------------------------
        # B. OTSU THRESHOLDING + PSM6
        # ----------------------------------------------------

        otsu_image = apply_otsu_threshold(gray)

        prediction_b = perform_ocr(otsu_image)

        wer_b = calculate_wer(
            reference,
            prediction_b
        )

        print(
            "B - Otsu PSM6:",
            round(wer_b, 2),
            "%"
        )

        save_image(
            receipt_id,
            "otsu",
            otsu_image
        )

        # ----------------------------------------------------
        # C. ADAPTIVE GAUSSIAN + PSM6
        # ----------------------------------------------------

        gaussian_image = apply_adaptive_gaussian(gray)

        prediction_c = perform_ocr(gaussian_image)

        wer_c = calculate_wer(
            reference,
            prediction_c
        )

        print(
            "C - Adaptive Gaussian PSM6:",
            round(wer_c, 2),
            "%"
        )

        save_image(
            receipt_id,
            "adaptive_gaussian",
            gaussian_image
        )

        # ----------------------------------------------------
        # D. ADAPTIVE MEAN + PSM6
        # ----------------------------------------------------

        mean_image = apply_adaptive_mean(gray)

        prediction_d = perform_ocr(mean_image)

        wer_d = calculate_wer(
            reference,
            prediction_d
        )

        print(
            "D - Adaptive Mean PSM6:",
            round(wer_d, 2),
            "%"
        )

        save_image(
            receipt_id,
            "adaptive_mean",
            mean_image
        )

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        results.append({

            "Receipt_ID": receipt_id,

            "Grayscale_PSM6_WER": round(
                wer_a, 2
            ),

            "Otsu_PSM6_WER": round(
                wer_b, 2
            ),

            "Adaptive_Gaussian_PSM6_WER": round(
                wer_c, 2
            ),

            "Adaptive_Mean_PSM6_WER": round(
                wer_d, 2
            )

        })

    # ========================================================
    # 10. RESULTS SUMMARY
    # ========================================================

    if not results:

        print("\nNo results generated.")
        return

    df = pd.DataFrame(results)

    # Save detailed CSV
    csv_path = os.path.join(
        OUTPUT_DIR,
        "thresholding_experiment_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # Calculate average WER
    columns = [
        "Grayscale_PSM6_WER",
        "Otsu_PSM6_WER",
        "Adaptive_Gaussian_PSM6_WER",
        "Adaptive_Mean_PSM6_WER"
    ]

    averages = df[columns].mean()

    print("\n========================================")
    print("FINAL THRESHOLDING RESULTS")
    print("========================================")

    for method, average in averages.items():

        print(
            method,
            ":",
            round(average, 2),
            "%"
        )

    print("\nDetailed Results:")

    print(df.to_string(index=False))

    # Find the best method in this sample
    best_method = averages.idxmin()

    best_score = averages.min()

    print("\nBest method in this five-receipt sample:")

    print(best_method)

    print(
        "Average WER:",
        round(best_score, 2),
        "%"
    )

    # Save summary
    summary_path = os.path.join(
        OUTPUT_DIR,
        "thresholding_experiment_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "OCR THRESHOLDING EXPERIMENT\n"
        )

        file.write(
            "===========================\n\n"
        )

        file.write(
            f"Number of receipts: {len(df)}\n\n"
        )

        for method, average in averages.items():

            file.write(
                f"{method}: {average:.2f}%\n"
            )

        file.write(
            f"\nBest method: {best_method}\n"
        )

        file.write(
            f"Best average WER: {best_score:.2f}%\n"
        )

        file.write("\nDetailed Results:\n")

        file.write(
            df.to_string(index=False)
        )

    print("\n========================================")
    print("EXPERIMENT COMPLETED")
    print("========================================")

    print("\nCSV saved:", csv_path)

    print("\nSummary saved:", summary_path)

    print("\nOutput folder:", OUTPUT_DIR)


# ============================================================
# 11. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
