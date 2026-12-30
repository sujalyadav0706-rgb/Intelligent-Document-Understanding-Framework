
import cv2
import pytesseract
from pathlib import Path

receipt_ids = [
    "X51007846360",
    "X51007846282",
    "X51006912998"
]

image_folder = Path("Dataset/Raw/test/images")
output_folder = Path("Output/Preprocessing_Test")
output_folder.mkdir(parents=True, exist_ok=True)

for receipt_id in receipt_ids:

    print("\nProcessing:", receipt_id)

    image_path = image_folder / f"{receipt_id}.jpg"
    image = cv2.imread(str(image_path))

    if image is None:
        print("Image not found!")
        continue

    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Reduce noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Step 3: Apply Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Step 4: Find text area using foreground pixels
    # Ignore very small connected components when finding crop bounds.
    inverted = cv2.bitwise_not(binary)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        inverted,
        connectivity=8
    )

    boxes = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area >= 8:
            boxes.append((x, y, w, h))

    if not boxes:
        print("Could not find text area.")
        continue

    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[0] + b[2] for b in boxes)
    y_max = max(b[1] + b[3] for b in boxes)

    # Step 5: Add padding around the crop
    padding = 25

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(binary.shape[1], x_max + padding)
    y_max = min(binary.shape[0], y_max + padding)

    cropped = binary[y_min:y_max, x_min:x_max]

    # Step 6: Resize image
    resized = cv2.resize(
        cropped,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # Save enhanced image
    image_output = output_folder / f"{receipt_id}_enhanced.jpg"
    cv2.imwrite(str(image_output), resized)

    # Step 7: Perform OCR
    extracted_text = pytesseract.image_to_string(
        resized,
        lang="eng",
        config="--psm 6"
    )

    # Save OCR text
    text_output = output_folder / f"{receipt_id}_ocr.txt"

    with open(text_output, "w", encoding="utf-8") as file:
        file.write(extracted_text)

    print("Enhanced image saved:", image_output)
    print("OCR text saved:", text_output)

print("\nPreprocessing experiment completed!")
