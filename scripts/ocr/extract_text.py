
import cv2
import pytesseract
from pathlib import Path

# 1. Define the receipt image path
image_path = Path(
    "Dataset/Raw/train/images/X00016469612.jpg"
)

# 2. Load the receipt image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Receipt image not found!")

# 3. Convert the image into grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 4. Extract text using Tesseract OCR
extracted_text = pytesseract.image_to_string(
    gray,
    lang="eng"
)

# 5. Display extracted text
print("\n========== OCR EXTRACTED TEXT ==========\n")
print(extracted_text)

# 6. Save extracted text
output_folder = Path("Output/Results")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "extracted_text.txt"

with open(output_file, "w", encoding="utf-8") as file:
    file.write(extracted_text)

print("\nOCR completed successfully!")
print(f"Text saved at: {output_file}")
