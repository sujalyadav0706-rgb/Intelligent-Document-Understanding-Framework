
import os
import re
import json
import cv2
import numpy as np
import pandas as pd
import pytesseract

from jiwer import wer


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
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
    "Cropping_Experiment"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Five selected receipts for diagnostic testing
SELECTED_RECEIPTS = [
    "X51005663309",
    "X51006619782",
    "X51005361906",
    "X51007846360",
    "X51007103597"
]

# Tesseract executable
# Change this path only if Tesseract is installed elsewhere.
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
# 3. CALCULATE WER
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

            # Find receipt ID from available annotation fields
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

            # Fallback: search all string values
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

                reference_text = " ".join(
                    str(word) for word in words
                )

            else:

                reference_text = str(words)

            annotations[receipt_id] = reference_text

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

        image_path = os.path.join(
            IMAGE_DIR,
            receipt_id + extension
        )

        if os.path.exists(image_path):
            return image_path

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
# 6. IMPROVED TEXT REGION CROPPING
# ============================================================

def crop_text_region(gray, padding=30):

    """
    Detect the text region using thresholding and
    connected components.

    Small isolated noise is filtered.
    A padding area is preserved around the detected region.
    """

    if gray is None:
        return None

    if not isinstance(gray, np.ndarray):
        return None

    if gray.size == 0 or len(gray.shape) != 2:
        return gray.copy()

    height, width = gray.shape

    # Slight blur to reduce isolated image noise
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # Convert dark text to white foreground
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Connect nearby character pixels
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Connected component analysis
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            cleaned,
            8
        )
    )

    valid_boxes = []

    for i in range(1, count):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[i, cv2.CC_STAT_AREA]

        # Remove very small isolated noise
        if area < 8:
            continue

        # Ignore tiny horizontal or vertical marks
        if h < 4 or w < 2:
            continue

        # Ignore unusually large components
        if area > height * width * 0.05:
            continue

        valid_boxes.append((x, y, w, h))

    # Safe fallback
    if not valid_boxes:
        print("No useful text region found. Using original image.")
        return gray.copy()

    # Combine the accepted component boundaries
    x_min = min(
        box[0] for box in valid_boxes
    )

    y_min = min(
        box[1] for box in valid_boxes
    )

    x_max = max(
        box[0] + box[2] for box in valid_boxes
    )

    y_max = max(
        box[1] + box[3] for box in valid_boxes
    )

    # Add padding while staying inside image boundaries
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)

    x_max = min(width, x_max + padding)
    y_max = min(height, y_max + padding)

    cropped = gray[
        y_min:y_max,
        x_min:x_max
    ].copy()

    if cropped.size == 0:
        return gray.copy()

    return cropped


# ============================================================
# 7. RESIZE IMAGE
# ============================================================

def resize_image(image, scale=2):

    height, width = image.shape[:2]

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_CUBIC
    )

    return resized


# ============================================================
# 8. PERFORM OCR
# ============================================================

def perform_ocr(image, psm=None):

    if psm is None:

        config = ""

    else:

        config = f"--psm {psm}"

    text = pytesseract.image_to_string(
        image,
        lang="eng",
        config=config
    )

    return text


# ============================================================
# 9. SAVE CROPPED AND RESIZED IMAGES
# ============================================================

def save_experiment_images(
    receipt_id,
    cropped,
    resized
):

    cropped_path = os.path.join(
        OUTPUT_DIR,
        f"{receipt_id}_cropped.jpg"
    )

    resized_path = os.path.join(
        OUTPUT_DIR,
        f"{receipt_id}_resized.jpg"
    )

    cv2.imwrite(
        cropped_path,
        cropped
    )

    cv2.imwrite(
        resized_path,
        resized
    )


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    print("\n========================================")
    print("OCR CROPPING AND RESIZING EXPERIMENT")
    print("========================================")

    annotations = load_annotations()

    results = []

    for receipt_id in SELECTED_RECEIPTS:

        print("\n----------------------------------------")
        print("Processing:", receipt_id)
        print("----------------------------------------")

        # Find image
        image_path = find_receipt_image(receipt_id)

        if image_path is None:

            print("Image not found:", receipt_id)
            continue

        # Find reference annotation
        reference = annotations.get(receipt_id)

        if reference is None:

            print("Annotation not found:", receipt_id)
            continue

        # Read image
        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:

            print("Unable to read image:", image_path)
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # A. GRAYSCALE DEFAULT
        # ----------------------------------------------------

        prediction_a = perform_ocr(
            gray,
            psm=None
        )

        wer_a = calculate_wer(
            reference,
            prediction_a
        )

        print(
            "A - Grayscale Default:",
            round(wer_a, 2),
            "%"
        )

        # ----------------------------------------------------
        # B. GRAYSCALE PSM 6
        # ----------------------------------------------------

        prediction_b = perform_ocr(
            gray,
            psm=6
        )

        wer_b = calculate_wer(
            reference,
            prediction_b
        )

        print(
            "B - Grayscale PSM 6:",
            round(wer_b, 2),
            "%"
        )

        # ----------------------------------------------------
        # C. CROPPED PSM 6
        # ----------------------------------------------------

        cropped = crop_text_region(
            gray,
            padding=30
        )

        prediction_c = perform_ocr(
            cropped,
            psm=6
        )

        wer_c = calculate_wer(
            reference,
            prediction_c
        )

        print(
            "C - Cropped PSM 6:",
            round(wer_c, 2),
            "%"
        )

        # ----------------------------------------------------
        # D. CROPPED + RESIZED PSM 6
        # ----------------------------------------------------

        resized = resize_image(
            cropped,
            scale=2
        )

        prediction_d = perform_ocr(
            resized,
            psm=6
        )

        wer_d = calculate_wer(
            reference,
            prediction_d
        )

        print(
            "D - Cropped + Resized PSM 6:",
            round(wer_d, 2),
            "%"
        )

        # Save images for visual inspection
        save_experiment_images(
            receipt_id,
            cropped,
            resized
        )

        # Save results
        results.append({

            "Receipt_ID": receipt_id,

            "Grayscale_Default_WER": round(
                wer_a, 2
            ),

            "Grayscale_PSM6_WER": round(
                wer_b, 2
            ),

            "Cropped_PSM6_WER": round(
                wer_c, 2
            ),

            "Cropped_Resized_PSM6_WER": round(
                wer_d, 2
            )

        })

    # ========================================================
    # 11. RESULTS SUMMARY
    # ========================================================

    if not results:

        print("\nNo results generated.")
        return

    df = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "cropping_experiment_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # Calculate averages
    average_a = df[
        "Grayscale_Default_WER"
    ].mean()

    average_b = df[
        "Grayscale_PSM6_WER"
    ].mean()

    average_c = df[
        "Cropped_PSM6_WER"
    ].mean()

    average_d = df[
        "Cropped_Resized_PSM6_WER"
    ].mean()

    print("\n========================================")
    print("FINAL EXPERIMENT SUMMARY")
    print("========================================")

    print(
        "Grayscale Default:",
        round(average_a, 2),
        "%"
    )

    print(
        "Grayscale PSM6:",
        round(average_b, 2),
        "%"
    )

    print(
        "Cropped PSM6:",
        round(average_c, 2),
        "%"
    )

    print(
        "Cropped + Resized PSM6:",
        round(average_d, 2),
        "%"
    )

    print("\nDetailed Results:")

    print(df.to_string(index=False))

    # Save summary text
    summary_path = os.path.join(
        OUTPUT_DIR,
        "cropping_experiment_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "OCR CROPPING AND RESIZING EXPERIMENT\n"
        )

        file.write(
            "====================================\n\n"
        )

        file.write(
            f"Number of receipts: {len(df)}\n\n"
        )

        file.write(
            f"Grayscale Default: {average_a:.2f}%\n"
        )

        file.write(
            f"Grayscale PSM6: {average_b:.2f}%\n"
        )

        file.write(
            f"Cropped PSM6: {average_c:.2f}%\n"
        )

        file.write(
            f"Cropped + Resized PSM6: {average_d:.2f}%\n"
        )

        file.write("\n\nDetailed Results:\n")

        file.write(
            df.to_string(index=False)
        )

    print("\n========================================")
    print("EXPERIMENT COMPLETED")
    print("========================================")

    print("\nResults saved:")
    print(csv_path)

    print("\nSummary saved:")
    print(summary_path)

    print("\nOutput folder:")
    print(OUTPUT_DIR)


# ============================================================
# 12. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
