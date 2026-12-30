
import csv
import io
import subprocess
from pathlib import Path

from PIL import Image
from transformers import LayoutLMv3Processor


# ------------------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_DIR / "Dataset" / "Raw" / "train" / "images"

TESSERACT_EXE = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

MODEL_NAME = "microsoft/layoutlmv3-base"
MAX_LENGTH = 512


# ------------------------------------------------------------
# 2. CHECK REQUIRED FILES
# ------------------------------------------------------------

print("=" * 65)
print("LAYOUTLMv3 - SROIE RECEIPT PROCESSING TEST")
print("=" * 65)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image directory not found: {IMAGE_DIR}"
    )

if not TESSERACT_EXE.exists():
    raise FileNotFoundError(
        f"Tesseract executable not found: {TESSERACT_EXE}"
    )

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

if not image_files:
    image_files = sorted(IMAGE_DIR.glob("*.jpeg"))

if not image_files:
    raise FileNotFoundError(
        "No JPG/JPEG receipt images found."
    )

image_path = image_files[0]

print("\nSelected receipt:", image_path.name)


# ------------------------------------------------------------
# 3. OPEN RECEIPT IMAGE
# ------------------------------------------------------------

image = Image.open(image_path).convert("RGB")

image_width, image_height = image.size

print("Image dimensions:", image.size)


# ------------------------------------------------------------
# 4. RUN TESSERACT OCR AND GET WORD BOXES
# ------------------------------------------------------------

print("\nRunning Tesseract OCR...")

result = subprocess.run(
    [
        str(TESSERACT_EXE),
        str(image_path),
        "stdout",
        "tsv",
        "--psm",
        "6"
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace"
)

if result.returncode != 0:
    raise RuntimeError(
        "Tesseract failed:\n" + result.stderr
    )

reader = csv.DictReader(
    io.StringIO(result.stdout),
    delimiter="\t"
)

words = []
boxes = []

for row in reader:

    word = row.get("text", "").strip()

    if not word:
        continue

    try:
        confidence = float(row["conf"])

        left = int(row["left"])
        top = int(row["top"])
        width = int(row["width"])
        height = int(row["height"])

    except (ValueError, KeyError):
        continue

    if confidence < 0:
        continue

    # Convert pixel coordinates into LayoutLM's 0-1000 scale.
    x0 = int(1000 * left / image_width)
    y0 = int(1000 * top / image_height)

    x1 = int(1000 * (left + width) / image_width)
    y1 = int(1000 * (top + height) / image_height)

    # Keep coordinates inside the allowed range.
    x0 = max(0, min(1000, x0))
    y0 = max(0, min(1000, y0))
    x1 = max(x0, min(1000, x1))
    y1 = max(y0, min(1000, y1))

    words.append(word)
    boxes.append([x0, y0, x1, y1])


if not words:
    raise RuntimeError(
        "Tesseract did not return any usable OCR words."
    )

print("OCR words extracted:", len(words))

print("\nFirst 15 OCR words:")

for word, box in list(zip(words, boxes))[:15]:
    print(f"{word:20s} {box}")


# ------------------------------------------------------------
# 5. LOAD LAYOUTLMv3 PROCESSOR
# ------------------------------------------------------------

print("\nLoading LayoutLMv3 processor...")
print("Model identifier:", MODEL_NAME)

processor = LayoutLMv3Processor.from_pretrained(
    MODEL_NAME,
    apply_ocr=False
)

print("Processor loaded successfully.")


# ------------------------------------------------------------
# 6. PREPARE MULTIMODAL MODEL INPUT
# ------------------------------------------------------------

print("\nPreparing image, text and bounding boxes...")

encoding = processor(
    images=image,
    text=words,
    boxes=boxes,
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)


# ------------------------------------------------------------
# 7. VERIFY GENERATED TENSORS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("LAYOUTLMv3 INPUT VERIFICATION")
print("=" * 65)

for key, tensor in encoding.items():

    print(
        f"{key:20s} "
        f"Shape: {tuple(tensor.shape)} "
        f"Data type: {tensor.dtype}"
    )

print("\nNumber of OCR words:", len(words))

print(
    "Number of tokens:",
    int(encoding["attention_mask"].sum().item())
)

print(
    "Bounding box tensor:",
    tuple(encoding["bbox"].shape)
)

print(
    "Image tensor:",
    tuple(encoding["pixel_values"].shape)
)


# ------------------------------------------------------------
# 8. SAVE TEST SUMMARY
# ------------------------------------------------------------

output_dir = (
    PROJECT_DIR
    / "Output"
    / "Deep_Learning"
    / "LayoutLMv3_Feasibility_Test"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

report_path = output_dir / "layoutlmv3_input_test_report.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("LAYOUTLMv3 SROIE INPUT FEASIBILITY TEST\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Receipt: {image_path.name}\n")
    file.write(f"Image dimensions: {image.size}\n")
    file.write(f"OCR words: {len(words)}\n")
    file.write(f"Model identifier: {MODEL_NAME}\n")
    file.write("Processor: Successfully loaded\n\n")

    file.write("Generated tensor shapes:\n")

    for key, tensor in encoding.items():
        file.write(
            f"{key}: {tuple(tensor.shape)}\n"
        )

    file.write(
        "\nThis is an input-processing feasibility test only.\n"
    )

    file.write(
        "No LayoutLMv3 model weights were loaded.\n"
    )

    file.write(
        "No model training or entity accuracy evaluation was performed.\n"
    )

print("\nReport saved:")
print(report_path)

print("\n" + "=" * 65)
print("LAYOUTLMv3 INPUT TEST COMPLETED SUCCESSFULLY")
print("=" * 65)
