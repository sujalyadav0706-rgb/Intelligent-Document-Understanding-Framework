
import os
import cv2
import pandas as pd
import pytesseract
from pytesseract import Output

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMAGE_DIR = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "images"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "PSM6_All",
    "Confidence_Analysis",
    "Missing_Confidence_Investigation",
    "PSM_Comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RECEIPTS = [
    "X51005749904",
    "X51006619564",
    "X51006619703",
    "X51006620182"
]

PSM_MODES = [3, 4, 6, 11, 12]

results = []

print("=" * 70)
print("MISSING RECEIPTS - PSM MODE COMPARISON")
print("=" * 70)

for receipt_id in RECEIPTS:

    print("\n" + "=" * 60)
    print("Receipt:", receipt_id)
    print("=" * 60)

    image_path = os.path.join(
        IMAGE_DIR, receipt_id + ".jpg"
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Image could not be loaded!")
        continue

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    print("Image dimensions:", gray.shape)
    print("Minimum pixel:", gray.min())
    print("Maximum pixel:", gray.max())
    print("Mean pixel:", round(float(gray.mean()), 2))

    for psm in PSM_MODES:

        config = f"--oem 3 --psm {psm}"

        text = pytesseract.image_to_string(
            gray,
            lang="eng",
            config=config
        )

        data = pytesseract.image_to_data(
            gray,
            lang="eng",
            config=config,
            output_type=Output.DATAFRAME
        )

        # Avoid Pandas fillna warning by converting to string dtype.
        text_column = data["text"].astype("string").str.strip()

        valid = data[
            text_column.notna()
            & text_column.ne("")
            & (pd.to_numeric(
                data["conf"], errors="coerce"
            ) >= 0)
        ].copy()

        word_count = len(valid)
        character_count = len(text.strip())

        print(
            f"PSM {psm}: "
            f"Words={word_count}, "
            f"Characters={character_count}"
        )

        print("OCR preview:", repr(text[:250]))

        # Save complete OCR text for each mode.
        text_file = os.path.join(
            OUTPUT_DIR,
            f"{receipt_id}_PSM{psm}.txt"
        )

        with open(
            text_file, "w", encoding="utf-8"
        ) as file:
            file.write(text)

        results.append({
            "Receipt_ID": receipt_id,
            "PSM": psm,
            "Recognized_Words": word_count,
            "Recognized_Characters": character_count,
            "Mean_Confidence": (
                pd.to_numeric(
                    valid["conf"], errors="coerce"
                ).mean()
                if word_count > 0 else None
            )
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "psm_comparison_results.csv"),
    index=False
)

print("\n" + "=" * 70)
print("PSM COMPARISON COMPLETED")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nResults saved in:")
print(OUTPUT_DIR)
