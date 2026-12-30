
import csv
import io
import json
import subprocess
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    LayoutLMv3Model,
    LayoutLMv3Processor
)

# ============================================================
# 1. SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_DIR
    / "Dataset"
    / "Raw"
    / "train"
    / "images"
)

TESSERACT_EXE = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

MODEL_NAME = "microsoft/layoutlmv3-base"

MAX_LENGTH = 256

# Limit CPU threads for this laptop.
torch.set_num_threads(2)

# ============================================================
# 2. OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    PROJECT_DIR
    / "Output"
    / "Deep_Learning"
    / "LayoutLMv3_Inference"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# 3. CHECK FILES
# ============================================================

print("=" * 70)
print("LAYOUTLMv3 PRETRAINED MODEL INFERENCE")
print("=" * 70)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image directory not found: {IMAGE_DIR}"
    )

if not TESSERACT_EXE.exists():
    raise FileNotFoundError(
        f"Tesseract not found: {TESSERACT_EXE}"
    )

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

if not image_files:
    image_files = sorted(IMAGE_DIR.glob("*.jpeg"))

if not image_files:
    raise FileNotFoundError(
        "No receipt images found."
    )

image_path = image_files[0]

print("\nReceipt:", image_path.name)

# ============================================================
# 4. OPEN IMAGE
# ============================================================

image = Image.open(image_path).convert("RGB")

image_width, image_height = image.size

print("Image size:", image.size)

# ============================================================
# 5. EXTRACT OCR WORDS AND BOXES
# ============================================================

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
        "Tesseract OCR failed:\n" + result.stderr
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

    x0 = int(1000 * left / image_width)
    y0 = int(1000 * top / image_height)

    x1 = int(
        1000 * (left + width) / image_width
    )

    y1 = int(
        1000 * (top + height) / image_height
    )

    x0 = max(0, min(1000, x0))
    y0 = max(0, min(1000, y0))

    x1 = max(x0, min(1000, x1))
    y1 = max(y0, min(1000, y1))

    words.append(word)

    boxes.append([
        x0,
        y0,
        x1,
        y1
    ])

if not words:
    raise RuntimeError(
        "No usable OCR words were extracted."
    )

print("OCR words:", len(words))

# ============================================================
# 6. LOAD PROCESSOR
# ============================================================

print("\nLoading LayoutLMv3 processor...")

processor = LayoutLMv3Processor.from_pretrained(
    MODEL_NAME,
    apply_ocr=False
)

print("Processor loaded.")

# ============================================================
# 7. PREPARE MODEL INPUT
# ============================================================

print("\nPreparing model input...")

encoding = processor(
    images=image,
    text=words,
    boxes=boxes,
    truncation=True,
    padding="max_length",
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

print("Input preparation successful.")

for key, value in encoding.items():
    print(
        f"{key:20s}: {tuple(value.shape)}"
    )

# ============================================================
# 8. LOAD PRETRAINED LAYOUTLMv3 MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING PRETRAINED LAYOUTLMv3 MODEL")
print("=" * 70)

print("Model:", MODEL_NAME)
print("Device: CPU")
print("This step downloads the pretrained model weights.")

start_loading = time.perf_counter()

model = LayoutLMv3Model.from_pretrained(
    MODEL_NAME
)

model.eval()

loading_time = (
    time.perf_counter() - start_loading
)

print("\nModel loaded successfully.")

print(
    "Model loading time:",
    round(loading_time, 2),
    "seconds"
)

print(
    "Hidden size:",
    model.config.hidden_size
)

print(
    "Number of transformer layers:",
    model.config.num_hidden_layers
)

# ============================================================
# 9. RUN NEURAL NETWORK INFERENCE
# ============================================================

print("\n" + "=" * 70)
print("RUNNING LAYOUTLMv3 INFERENCE")
print("=" * 70)

start_inference = time.perf_counter()

with torch.inference_mode():

    outputs = model(
        **encoding
    )

inference_time = (
    time.perf_counter() - start_inference
)

hidden_states = outputs.last_hidden_state

print("\nInference completed successfully.")

print(
    "Inference time:",
    round(inference_time, 2),
    "seconds"
)

print(
    "Last hidden state shape:",
    tuple(hidden_states.shape)
)

print(
    "Hidden representation size:",
    hidden_states.shape[-1]
)

# ============================================================
# 10. CHECK OUTPUT
# ============================================================

if not torch.isfinite(hidden_states).all():
    raise RuntimeError(
        "Model output contains invalid numerical values."
    )

print("\nModel output contains valid numerical values.")

print(
    "Output mean:",
    round(hidden_states.mean().item(), 6)
)

print(
    "Output standard deviation:",
    round(hidden_states.std().item(), 6)
)

# ============================================================
# 11. SAVE RESULTS
# ============================================================

summary = {
    "receipt_id": image_path.stem,
    "model": MODEL_NAME,
    "device": "CPU",
    "ocr_word_count": len(words),
    "max_text_length": MAX_LENGTH,
    "hidden_size": model.config.hidden_size,
    "transformer_layers": model.config.num_hidden_layers,
    "hidden_state_shape": list(hidden_states.shape),
    "model_loading_seconds": round(loading_time, 2),
    "inference_seconds": round(inference_time, 2),
    "output_mean": round(
        hidden_states.mean().item(), 6
    ),
    "output_standard_deviation": round(
        hidden_states.std().item(), 6
    ),
    "numerical_output_valid": True,
    "training_performed": False,
    "entity_classification_performed": False
}

json_path = OUTPUT_DIR / "layoutlmv3_inference_summary.json"

with open(
    json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

report_path = OUTPUT_DIR / "layoutlmv3_inference_report.txt"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "LAYOUTLMv3 PRETRAINED MODEL INFERENCE REPORT\n"
    )

    file.write("=" * 60 + "\n\n")

    for key, value in summary.items():
        file.write(f"{key}: {value}\n")

    file.write(
        "\nInterpretation:\n"
    )

    file.write(
        "The pretrained LayoutLMv3 backbone successfully "
        "processed the receipt image, OCR words and bounding boxes.\n"
    )

    file.write(
        "The model generated contextual document representations.\n"
    )

    file.write(
        "No SROIE-specific fine-tuning or entity classification "
        "was performed in this experiment.\n"
    )

print("\nSaved files:")
print(json_path)
print(report_path)

print("\n" + "=" * 70)
print("LAYOUTLMv3 PRETRAINED INFERENCE FINISHED")
print("=" * 70)