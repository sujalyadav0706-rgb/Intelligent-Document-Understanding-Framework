from pathlib import Path
import csv

SCRIPT_DIR = Path(__file__).resolve().parent

# Support execution from either the project root or scripts/maintenance.
if SCRIPT_DIR.parent.name.lower() == "scripts":
    ROOT = SCRIPT_DIR.parents[1]
else:
    ROOT = SCRIPT_DIR

OUTPUT = ROOT / "docs" / "project_inventory" / "script_inventory.csv"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

FOLDER_CATEGORIES = {
    "dataset": "Dataset Preparation",
    "ocr": "OCR",
    "preprocessing": "Preprocessing",
    "entity_extraction": "Entity Extraction",
    "evaluation": "Evaluation",
    "analysis": "Analysis / Diagnostics",
    "machine_learning": "Machine Learning",
    "deep_learning": "Deep Learning",
    "layoutlm": "LayoutLM",
    "visualization": "Visualization",
    "maintenance": "Maintenance",
}


def classify(path):
    if path.parent.name.lower() in FOLDER_CATEGORIES:
        return (
            FOLDER_CATEGORIES[path.parent.name.lower()],
            "Organized supporting script",
        )

    if path.name == "run_framework.py":
        return "Core Framework", "Core runtime component"

    if path.name.startswith("rule_based_entity_extraction"):
        return "Core Entity Extraction", "Core runtime component"

    return "Root Project Script", "Review classification"


files = sorted(
    path
    for path in list(ROOT.glob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
    if "__pycache__" not in path.parts
)

rows = []

for path in files:
    category, status = classify(path)

    rows.append({
        "Relative Path": str(path.relative_to(ROOT)),
        "File Name": path.name,
        "Category": category,
        "Initial Classification": status,
        "Purpose": "TO BE VERIFIED",
        "Execution Status": "NOT YET VERIFIED",
        "Used in Final Results": "TO BE CONFIRMED",
        "Dependencies": "TO BE CHECKED",
        "Final Decision": "PENDING",
    })

fields = [
    "Relative Path",
    "File Name",
    "Category",
    "Initial Classification",
    "Purpose",
    "Execution Status",
    "Used in Final Results",
    "Dependencies",
    "Final Decision",
]

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("=" * 60)
print("PYTHON SCRIPT INVENTORY CREATED")
print("=" * 60)
print("Project root:", ROOT)
print("Python files found:", len(files))
print("Inventory:", OUTPUT)

print("\nCATEGORY COUNTS:")

for category in sorted(set(row["Category"] for row in rows)):
    count = sum(row["Category"] == category for row in rows)
    print(f"{category}: {count}")

print("\nNo Python scripts were moved, renamed or deleted.")
