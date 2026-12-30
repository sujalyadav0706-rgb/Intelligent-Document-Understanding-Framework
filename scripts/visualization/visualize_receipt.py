
import json
import cv2
from pathlib import Path

# 1. Define file paths
image_path = Path("Dataset/Raw/train/images/X00016469612.jpg")
annotation_path = Path("Dataset/Raw/train/annotations.jsonl")

# 2. Load the receipt image
image = cv2.imread(str(image_path))

# 3. Find the matching annotation
with open(annotation_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record["key"] == "X00016469612":
            annotation = record
            break

# 4. Draw bounding boxes around words
for word, bbox in zip(annotation["words"], annotation["bboxes"]):

    x1, y1, x2, y2 = bbox

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        1
    )

# 5. Display the receipt
cv2.imshow("Receipt with Ground Truth Bounding Boxes", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
