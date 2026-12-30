
import json
import cv2
import pandas as pd
import pytesseract

from pathlib import Path
from tqdm import tqdm


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

ANNOTATION_FILE = (
    BASE_DIR / "Dataset" / "Raw" / "train" / "annotations.jsonl"
)

IMAGE_FOLDER = (
    BASE_DIR / "Dataset" / "Raw" / "train" / "images"
)

OUTPUT_FOLDER = (
    BASE_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "Training_OCR_PSM6"
)

CSV_OUTPUT = OUTPUT_FOLDER / "training_ocr_text.csv"
JSONL_OUTPUT = OUTPUT_FOLDER / "training_ocr_text.jsonl"
SUMMARY_OUTPUT = OUTPUT_FOLDER / "training_ocr_summary.txt"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ============================================================
# 2. CHECK INPUTS AND PREVENT ACCIDENTAL OVERWRITING
# ============================================================

print("=" * 70)
print("TRAINING DATASET OCR TEXT EXTRACTION")
print("=" * 70)

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(
        f"Annotation file not found: {ANNOTATION_FILE}"
    )

if not IMAGE_FOLDER.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_FOLDER}"
    )

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

if CSV_OUTPUT.exists() or JSONL_OUTPUT.exists():
    raise FileExistsError(
        "OCR output already exists. "
        "Rename or back up the existing output before rerunning."
    )


# ============================================================
# 3. LOAD TRAINING ANNOTATIONS
# ============================================================

annotations = []

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as file:

    for line in file:

        if line.strip():
            annotations.append(json.loads(line))


print("\nTraining annotations loaded:", len(annotations))


# ============================================================
# 4. EXTRACT OCR TEXT
# ============================================================

results = []

successful = 0
failed = 0

with open(
    JSONL_OUTPUT,
    "w",
    encoding="utf-8"
) as jsonl_file:

    for record in tqdm(
        annotations,
        desc="Extracting training OCR"
    ):

        receipt_id = str(record["key"])

        image_path = IMAGE_FOLDER / f"{receipt_id}.jpg"

        result = {
            "Receipt_ID": receipt_id,
            "Split": "train",
            "OCR_Method": "Grayscale + Tesseract OEM 3 PSM 6",
            "OCR_Text": "",
            "OCR_Status": "FAILED"
        }

        try:

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError("Image could not be loaded")

            # Convert image to grayscale.
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            # Extract OCR text using PSM 6.
            predicted_text = pytesseract.image_to_string(
                gray,
                lang="eng",
                config="--oem 3 --psm 6"
            )

            result["OCR_Text"] = predicted_text
            result["OCR_Status"] = "SUCCESS"

            successful += 1

        except Exception as error:

            result["OCR_Status"] = "FAILED"
            result["OCR_Text"] = ""

            print(
                f"\nError processing {receipt_id}: {error}"
            )

            failed += 1

        results.append(result)

        # Save each receipt immediately to JSONL.
        jsonl_file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

        jsonl_file.flush()


# ============================================================
# 5. CREATE RECEIPT-WISE CSV
# ============================================================

df = pd.DataFrame(results)

df.to_csv(
    CSV_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 6. CALCULATE EXTRACTION SUMMARY
# ============================================================

total_receipts = len(df)

empty_text = (
    df["OCR_Text"].fillna("").str.strip() == ""
).sum()

nonempty_text = total_receipts - empty_text

average_characters = (
    df["OCR_Text"].fillna("").str.len().mean()
)

average_words = (
    df["OCR_Text"]
    .fillna("")
    .str.split()
    .str.len()
    .mean()
)

summary = [
    "TRAINING DATASET OCR EXTRACTION SUMMARY",
    "=" * 60,
    f"Total annotations: {total_receipts}",
    f"Successful OCR operations: {successful}",
    f"Failed OCR operations: {failed}",
    f"Receipts with non-empty OCR text: {nonempty_text}",
    f"Receipts with empty OCR text: {empty_text}",
    f"Average characters per receipt: {average_characters:.2f}",
    f"Average words per receipt: {average_words:.2f}",
    "",
    "OCR CONFIGURATION",
    "Preprocessing: Grayscale",
    "Language: English",
    "OEM: 3",
    "PSM: 6",
    "",
    "OUTPUT FILES",
    str(CSV_OUTPUT),
    str(JSONL_OUTPUT),
    str(SUMMARY_OUTPUT)
]

with open(
    SUMMARY_OUTPUT,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(summary))


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRAINING OCR EXTRACTION COMPLETED")
print("=" * 70)

print("Total annotations:", total_receipts)
print("Successful OCR operations:", successful)
print("Failed OCR operations:", failed)
print("Non-empty OCR text:", nonempty_text)
print("Empty OCR text:", empty_text)

print(
    "Average words per receipt:",
    round(average_words, 2)
)

print("\nOutput folder:")
print(OUTPUT_FOLDER)

print("\nCSV:", CSV_OUTPUT)
print("JSONL:", JSONL_OUTPUT)
print("Summary:", SUMMARY_OUTPUT)
