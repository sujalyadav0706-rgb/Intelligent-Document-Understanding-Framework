
import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMAGE_DIR = os.path.join(
    BASE_DIR, "Dataset", "Raw", "test", "images"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "PSM6_All",
    "Confidence_Analysis",
    "Missing_Confidence_Investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RECEIPTS = [
    "X51005749904",
    "X51006619564",
    "X51006619703",
    "X51006620182"
]

ROTATIONS = [
    ("Original", None),
    ("90 Degrees", cv2.ROTATE_90_CLOCKWISE),
    ("180 Degrees", cv2.ROTATE_180),
    ("270 Degrees", cv2.ROTATE_90_COUNTERCLOCKWISE)
]

CELL_W = 450
CELL_H = 270

contact_sheet = np.full(
    (len(RECEIPTS) * CELL_H, len(ROTATIONS) * CELL_W, 3),
    255,
    dtype=np.uint8
)

for row, receipt_id in enumerate(RECEIPTS):

    image_path = os.path.join(
        IMAGE_DIR, receipt_id + ".jpg"
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Could not load:", receipt_id)
        continue

    for col, (label, rotation) in enumerate(ROTATIONS):

        if rotation is None:
            rotated = image.copy()
        else:
            rotated = cv2.rotate(image, rotation)

        h, w = rotated.shape[:2]

        scale = min(
            (CELL_W - 20) / w,
            (CELL_H - 55) / h
        )

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
            rotated,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        x = col * CELL_W + (CELL_W - new_w) // 2
        y = row * CELL_H + 45 + (CELL_H - 55 - new_h) // 2

        contact_sheet[
            y:y + new_h,
            x:x + new_w
        ] = resized

        cv2.putText(
            contact_sheet,
            f"{receipt_id} - {label}",
            (col * CELL_W + 10, row * CELL_H + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

output_path = os.path.join(
    OUTPUT_DIR,
    "missing_receipts_orientation_contact_sheet.png"
)

cv2.imwrite(output_path, contact_sheet)

print("Contact sheet created successfully!")
print(output_path)
