
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

# 1. Define the receipt image path
image_path = Path(
    "Dataset/Raw/train/images/X00016469612.jpg"
)

# 2. Create output directory
output_path = Path("Output/Images")
output_path.mkdir(parents=True, exist_ok=True)

# 3. Load original image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Receipt image not found!")

# 4. Convert BGR image to RGB for displaying with Matplotlib
original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 5. Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 6. Apply Gaussian blur to reduce noise
denoised = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
)

# 7. Apply adaptive thresholding
threshold = cv2.adaptiveThreshold(
    denoised,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    10
)

# 8. Save processed images
cv2.imwrite(str(output_path / "receipt_grayscale.jpg"), gray)
cv2.imwrite(str(output_path / "receipt_denoised.jpg"), denoised)
cv2.imwrite(str(output_path / "receipt_threshold.jpg"), threshold)

# 9. Display all processing stages
images = [
    original,
    gray,
    denoised,
    threshold
]

titles = [
    "Original Receipt",
    "Grayscale",
    "Gaussian Blur",
    "Adaptive Thresholding"
]

plt.figure(figsize=(14, 12))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap="gray" if i > 0 else None)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Image preprocessing completed successfully!")
