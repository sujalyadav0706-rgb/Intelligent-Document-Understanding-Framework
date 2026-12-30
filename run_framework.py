
"""
Intelligent Document Understanding Framework
--------------------------------------------
Core pipeline:
1. Load a receipt image.
2. Extract OCR text using Tesseract PSM 6.
3. Extract Company using V3.
4. Extract Address using V2.
5. Extract Date using V3.
6. Extract Total using V8.1, with V3 as fallback.
7. Save OCR text and structured JSON output.
"""

import argparse
import json
import sys
from pathlib import Path

import pytesseract
from PIL import Image

import rule_based_entity_extraction_v2 as v2
import rule_based_entity_extraction_v3 as v3
from rule_based_entity_extraction_v8_1 import extract_total_v8_1

BASE_DIR = Path(__file__).resolve().parent

TEST_IMAGE_DIR = BASE_DIR / "Dataset" / "Raw" / "test" / "images"

OUTPUT_DIR = BASE_DIR / "Output" / "Final_Framework_Demo"

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

TESSERACT_CONFIG = "--psm 6"

def configure_tesseract():
    """Configure and verify the Tesseract executable."""

    if not TESSERACT_PATH.exists():
        raise FileNotFoundError(
            f"Tesseract executable not found: {TESSERACT_PATH}"
        )

    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)

def select_receipt_image(image_argument=None):
    """Select the supplied receipt or the first test receipt."""

    if image_argument:
        image_path = Path(image_argument)

        if not image_path.is_absolute():
            image_path = BASE_DIR / image_path

        if not image_path.exists():
            raise FileNotFoundError(
                f"Receipt image not found: {image_path}"
            )

        return image_path

    if not TEST_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Test image directory not found: {TEST_IMAGE_DIR}"
        )

    supported_extensions = {".jpg", ".jpeg", ".png"}

    images = sorted(
        path
        for path in TEST_IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    )

    if not images:
        raise FileNotFoundError(
            f"No supported receipt images found in {TEST_IMAGE_DIR}"
        )

    return images[0]

def perform_ocr(image_path):
    """Extract text from the receipt image using Tesseract."""

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        ocr_text = pytesseract.image_to_string(
            image,
            config=TESSERACT_CONFIG
        )

    return ocr_text

def extract_entities(ocr_text):
    """Run the tested entity extraction functions."""

    # Company extraction: V3
    company, company_source = v3.extract_company(ocr_text)

    # Address extraction: V2
    address = v2.extract_address(ocr_text)

    # Date extraction: V3
    date, date_source = v3.extract_date(ocr_text)

    # Original total extraction: V3
    v3_total, v3_total_source, v3_total_trace = (
        v3.extract_total(ocr_text)
    )

    # Improved total extraction: V8.1
    # The existing V8.1 test script passes the V3 prediction
    # as its fallback argument.
    final_total, total_decision, total_candidates = (
        extract_total_v8_1(ocr_text, v3_total)
    )

    return {
        "company": {
            "prediction": company,
            "source": company_source
        },
        "address": {
            "prediction": address
        },
        "date": {
            "prediction": date,
            "source": date_source
        },
        "total": {
            "v3_prediction": v3_total,
            "v3_source_line": v3_total_source,
            "v3_trace": v3_total_trace,
            "final_prediction": final_total,
            "decision": total_decision,
            "candidates": total_candidates
        }
    }

def save_results(image_path, ocr_text, entities):
    """Save OCR text and extracted entities."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    receipt_id = image_path.stem

    ocr_file = OUTPUT_DIR / f"{receipt_id}_ocr.txt"
    json_file = OUTPUT_DIR / f"{receipt_id}_results.json"

    ocr_file.write_text(
        ocr_text,
        encoding="utf-8"
    )

    result = {
        "framework": "Intelligent Document Understanding Framework",
        "receipt_id": receipt_id,
        "image_path": str(image_path),
        "ocr_engine": "Tesseract",
        "ocr_configuration": TESSERACT_CONFIG,
        "ocr_text": ocr_text,
        "extracted_entities": entities
    }

    with json_file.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    return ocr_file, json_file

def display_results(image_path, ocr_text, entities):
    """Display the pipeline results in the terminal."""

    print("\n" + "=" * 65)
    print("INTELLIGENT DOCUMENT UNDERSTANDING FRAMEWORK")
    print("=" * 65)

    print(f"\nReceipt: {image_path.name}")

    print("\n[1] OCR TEXT")
    print("-" * 65)
    print(ocr_text[:3000] if ocr_text.strip() else "No OCR text detected.")

    print("\n[2] ENTITY EXTRACTION")
    print("-" * 65)

    company = entities["company"]["prediction"]
    address = entities["address"]["prediction"]
    date = entities["date"]["prediction"]
    total = entities["total"]["final_prediction"]

    print(f"Company : {company or 'Not found'}")
    print(f"Address : {address or 'Not found'}")
    print(f"Date    : {date or 'Not found'}")
    print(f"Total   : {total if total not in (None, '') else 'Not found'}")

    print("\n[3] EXTRACTION SOURCES")
    print("-" * 65)

    print("Company source:", entities["company"]["source"])
    print("Date source   :", entities["date"]["source"])
    print("V3 total trace:", entities["total"]["v3_trace"])
    print("V8.1 decision :", entities["total"]["decision"])

    print("\n[4] OUTPUT")
    print("-" * 65)
    print("Receipt image :", image_path)
    print("Results saved successfully if no error occurred.")

    print("\n" + "=" * 65)

def main():
    parser = argparse.ArgumentParser(
        description="Run the Intelligent Document Understanding Framework."
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Optional path to a receipt image."
    )

    args = parser.parse_args()

    try:
        configure_tesseract()

        image_path = select_receipt_image(args.image)

        print("\nLoading receipt:", image_path.name)
        print("Running OCR...")

        ocr_text = perform_ocr(image_path)

        print("Running entity extraction...")

        entities = extract_entities(ocr_text)

        ocr_file, json_file = save_results(
            image_path,
            ocr_text,
            entities
        )

        display_results(
            image_path,
            ocr_text,
            entities
        )

        print("\nSaved files:")
        print("OCR text :", ocr_file)
        print("JSON     :", json_file)

    except Exception as error:
        print("\nFRAMEWORK EXECUTION FAILED")
        print(type(error).__name__ + ":", error)
        sys.exit(1)

if __name__ == "__main__":
    main()
