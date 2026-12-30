
import cv2
import pytesseract
import os

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

image_path = os.path.join(
    "Dataset", "Raw", "test", "images",
    "X51005663309.jpg"
)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

text_oem1 = pytesseract.image_to_string(
    gray,
    lang="eng",
    config="--oem 1 --psm 6"
)

text_oem3 = pytesseract.image_to_string(
    gray,
    lang="eng",
    config="--oem 3 --psm 6"
)

print("=" * 60)
print("OEM 1 vs OEM 3 TEXT COMPARISON")
print("=" * 60)

print("OEM 1 characters:", len(text_oem1))
print("OEM 3 characters:", len(text_oem3))

print("\nExact text match:", text_oem1 == text_oem3)

print("\nOEM 1 output:")
print(text_oem1)

print("\nOEM 3 output:")
print(text_oem3)

if text_oem1 == text_oem3:
    print("\nBoth configurations produced identical text.")
else:
    print("\nThe configurations produced different OCR outputs.")
