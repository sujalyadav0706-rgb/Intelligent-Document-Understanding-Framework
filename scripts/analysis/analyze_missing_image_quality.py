
import cv2
import os
import numpy as np
import pandas as pd

IMAGE_DIR = "Dataset/Raw/test/images"

receipt_ids = [
    "X51005749904",
    "X51006619564",
    "X51006619703",
    "X51006620182"
]

results = []

print("=" * 65)
print("MISSING-CONFIDENCE RECEIPT IMAGE QUALITY ANALYSIS")
print("=" * 65)

for receipt_id in receipt_ids:

    image_path = os.path.join(
        IMAGE_DIR, receipt_id + ".jpg"
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", receipt_id)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)
    contrast = np.std(gray)

    p5 = np.percentile(gray, 5)
    p95 = np.percentile(gray, 95)

    dynamic_range = p95 - p5

    dark_pixels = np.mean(gray < 150) * 100

    results.append({
        "Receipt_ID": receipt_id,
        "Brightness": round(brightness, 2),
        "Contrast_STD": round(contrast, 2),
        "Dynamic_Range": round(dynamic_range, 2),
        "Dark_Pixel_Percentage": round(dark_pixels, 2)
    })

df = pd.DataFrame(results)

print("\nIMAGE QUALITY RESULTS")
print(df.to_string(index=False))

output_dir = (
    "Output/PSM6_All/Confidence_Analysis/"
    "Missing_Confidence_Investigation"
)

os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "missing_receipts_image_quality.csv"
)

df.to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)

print("\nAnalysis completed!")
