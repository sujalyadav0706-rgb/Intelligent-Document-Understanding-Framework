
import os
import cv2
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

IMAGE_FOLDER = "Dataset/Raw/test/images"

RESULT_FILE = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "adaptive_mean_all_receipts_results.csv"
)

OUTPUT_FOLDER = (
    "Output/PSM6_All/Adaptive_Mean_All/"
    "Visual_Inspection"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# 2. SELECT RECEIPTS FOR INSPECTION
# ============================================================

print("\n" + "=" * 65)
print("RECEIPT VISUAL COMPARISON")
print("=" * 65)

df = pd.read_csv(RESULT_FILE)

# Three most improved and three most worsened receipts
most_improved = df.sort_values(
    "WER_Improvement",
    ascending=False
).head(3)

most_worsened = df.sort_values(
    "WER_Improvement",
    ascending=True
).head(3)

selected = pd.concat(
    [most_improved, most_worsened]
).drop_duplicates(subset=["Receipt_ID"])

print("\nSelected receipts:")
print(selected[
    ["Receipt_ID", "PSM6_WER", "Adaptive_Mean_WER",
     "WER_Improvement"]
].to_string(index=False))


# ============================================================
# 3. FIND IMAGE FILE
# ============================================================

def find_receipt_image(receipt_id):

    extensions = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

    for extension in extensions:

        image_path = os.path.join(
            IMAGE_FOLDER,
            receipt_id + extension
        )

        if os.path.exists(image_path):
            return image_path

    # Try case-insensitive filename matching
    for filename in os.listdir(IMAGE_FOLDER):

        name, extension = os.path.splitext(filename)

        if name.lower() == receipt_id.lower():
            if extension.lower() in extensions:
                return os.path.join(IMAGE_FOLDER, filename)

    return None


# ============================================================
# 4. PROCESS AND DISPLAY IMAGES
# ============================================================

for _, row in selected.iterrows():

    receipt_id = row["Receipt_ID"]

    print("\nProcessing:", receipt_id)

    image_path = find_receipt_image(receipt_id)

    if image_path is None:
        print("Image not found:", receipt_id)
        continue

    # Load original image
    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image:", image_path)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Adaptive Mean Thresholding
    adaptive_mean = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    # ========================================================
    # DISPLAY COMPARISON
    # ========================================================

    plt.figure(figsize=(15, 7))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Receipt")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(adaptive_mean, cmap="gray")
    plt.title("Adaptive Mean Threshold")
    plt.axis("off")

    improvement = row["WER_Improvement"]

    plt.suptitle(
        f"Receipt: {receipt_id}\n"
        f"PSM6 WER: {row['PSM6_WER']:.2f}% | "
        f"Adaptive Mean WER: {row['Adaptive_Mean_WER']:.2f}% | "
        f"Improvement: {improvement:.2f} percentage points",
        fontsize=12
    )

    plt.tight_layout()

    # Save comparison
    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"{receipt_id}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("Saved:", output_path)

    plt.show()
    plt.close()


# ============================================================
# 5. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("VISUAL INSPECTION COMPLETED!")
print("=" * 65)

print("Output folder:", OUTPUT_FOLDER)
