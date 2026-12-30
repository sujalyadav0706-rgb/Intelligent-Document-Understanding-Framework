
import cv2
import pytesseract
from pathlib import Path

# Receipt IDs with high WER
receipt_ids = [
    "X51007846360",
    "X51007846282",
    "X51006912998"
]

image_folder = Path("Dataset/Raw/test/images")
output_folder = Path("Output/Results")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "worst_receipts_ocr.txt"

with open(output_file, "w", encoding="utf-8") as file:

    for receipt_id in receipt_ids:

        image_path = image_folder / f"{receipt_id}.jpg"

        image = cv2.imread(str(image_path))

        if image is None:
            print("Image not found:", receipt_id)
            continue

        # Same grayscale preprocessing as baseline
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Same Tesseract settings as baseline
        extracted_text = pytesseract.image_to_string(
            gray,
            lang="eng"
        )

        file.write("\n" + "=" * 50 + "\n")
        file.write(f"RECEIPT ID: {receipt_id}\n")
        file.write("=" * 50 + "\n")
        file.write(extracted_text)

        print("Processed:", receipt_id)

print("\nOCR text saved successfully!")
print("File:", output_file)
