
import cv2
import pytesseract
import os

# Tesseract executable
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Receipt image
image_path = os.path.join(
    "Dataset",
    "Raw",
    "test",
    "images",
    "X51005663309.jpg"
)

print("=" * 65)
print("TESSERACT OEM COMPATIBILITY TEST")
print("=" * 65)

# Check image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Test all OEM modes
oem_modes = {
    0: "Legacy engine",
    1: "LSTM engine",
    2: "Legacy + LSTM",
    3: "Default engine"
}

results = []

for oem, description in oem_modes.items():

    print(f"\nTesting OEM {oem}: {description}")

    try:
        config = f"--oem {oem} --psm 6"

        text = pytesseract.image_to_string(
            gray,
            lang="eng",
            config=config
        )

        results.append({
            "OEM": oem,
            "Description": description,
            "Status": "SUCCESS",
            "Characters": len(text)
        })

        print("Status: SUCCESS")
        print("Characters recognized:", len(text))
        print("Preview:")
        print(text[:300])

    except Exception as error:

        results.append({
            "OEM": oem,
            "Description": description,
            "Status": "FAILED",
            "Characters": 0
        })

        print("Status: FAILED")
        print("Error:", error)

print("\n" + "=" * 65)
print("FINAL COMPATIBILITY SUMMARY")
print("=" * 65)

for result in results:
    print(
        f"OEM {result['OEM']} | "
        f"{result['Description']} | "
        f"{result['Status']} | "
        f"Characters: {result['Characters']}"
    )
