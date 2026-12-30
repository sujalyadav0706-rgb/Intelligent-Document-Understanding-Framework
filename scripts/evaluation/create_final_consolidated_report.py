
from pathlib import Path
import csv
from datetime import datetime

# ============================================================
# INTELLIGENT DOCUMENT UNDERSTANDING
# FINAL CONSOLIDATED EVALUATION REPORT
# ============================================================

BASE_DIR = Path.cwd()

OUTPUT_DIR = (
    BASE_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Final_Consolidated_Evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "final_consolidated_evaluation_report.txt"
METRICS_PATH = OUTPUT_DIR / "final_entity_performance_summary.csv"
DIAGNOSTICS_PATH = OUTPUT_DIR / "company_address_diagnostic_summary.csv"

# ============================================================
# 1. FINAL TEST PERFORMANCE
# ============================================================

entity_metrics = [
    {
        "Entity": "Company",
        "Valid_Ground_Truth": 361,
        "Exact_Matches": 128,
        "Errors": 233,
        "Accuracy_Percent": 35.46,
        "Precision": 0.3657,
        "Recall": 0.3546,
        "F1_Score": 0.3601
    },
    {
        "Entity": "Address",
        "Valid_Ground_Truth": 361,
        "Exact_Matches": 121,
        "Errors": 240,
        "Accuracy_Percent": 33.52,
        "Precision": 0.3528,
        "Recall": 0.3352,
        "F1_Score": 0.3438
    },
    {
        "Entity": "Date",
        "Valid_Ground_Truth": 351,
        "Exact_Matches": 263,
        "Errors": 88,
        "Accuracy_Percent": 74.93,
        "Precision": 0.9427,
        "Recall": 0.7493,
        "F1_Score": 0.8349
    },
    {
        "Entity": "Total",
        "Valid_Ground_Truth": 361,
        "Exact_Matches": 237,
        "Errors": 124,
        "Accuracy_Percent": 65.65,
        "Precision": 0.7461,
        "Recall": 0.6565,
        "F1_Score": 0.6984
    }
]

# ============================================================
# 2. COMPANY AND ADDRESS ERROR DIAGNOSTICS
# ============================================================

diagnostics = [
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "Strong OCR support; possible extraction error",
        "Receipt_Count": 190,
        "Percentage": 79.17
    },
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "Partial OCR support; possible extraction error",
        "Receipt_Count": 28,
        "Percentage": 11.67
    },
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "No strong ground-truth match in OCR",
        "Receipt_Count": 13,
        "Percentage": 5.42
    },
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "Correct text likely in OCR but not extracted",
        "Receipt_Count": 4,
        "Percentage": 1.67
    },
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "Weak OCR support; possible OCR or layout error",
        "Receipt_Count": 4,
        "Percentage": 1.67
    },
    {
        "Entity": "Address",
        "Diagnostic_Category":
            "Possible extraction or OCR quality error",
        "Receipt_Count": 1,
        "Percentage": 0.42
    },
    {
        "Entity": "Company",
        "Diagnostic_Category":
            "Strong OCR support; possible extraction error",
        "Receipt_Count": 159,
        "Percentage": 68.24
    },
    {
        "Entity": "Company",
        "Diagnostic_Category":
            "Partial OCR support; possible extraction error",
        "Receipt_Count": 40,
        "Percentage": 17.17
    },
    {
        "Entity": "Company",
        "Diagnostic_Category":
            "Weak OCR support; possible OCR or layout error",
        "Receipt_Count": 23,
        "Percentage": 9.87
    },
    {
        "Entity": "Company",
        "Diagnostic_Category":
            "No strong ground-truth match in OCR",
        "Receipt_Count": 10,
        "Percentage": 4.29
    },
    {
        "Entity": "Company",
        "Diagnostic_Category":
            "Correct text likely in OCR but not extracted",
        "Receipt_Count": 1,
        "Percentage": 0.43
    }
]

# ============================================================
# 3. SAVE CSV SUMMARIES
# ============================================================

with open(
    METRICS_PATH,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(entity_metrics[0].keys())
    )
    writer.writeheader()
    writer.writerows(entity_metrics)

with open(
    DIAGNOSTICS_PATH,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(diagnostics[0].keys())
    )
    writer.writeheader()
    writer.writerows(diagnostics)

# ============================================================
# 4. SOURCE FILE AVAILABILITY
# ============================================================

source_files = [
    Path(
        "Output/PSM6_All/Confidence_Analysis/"
        "Final_Confidence_Report/"
        "final_ocr_confidence_analysis_report.txt"
    ),
    Path(
        "Output/NLP_Entity_Extraction/"
        "V8_1_Test_Evaluation/Corrected_Test_Evaluation/"
        "corrected_v8_1_test_report.txt"
    ),
    Path(
        "Output/NLP_Entity_Extraction/"
        "V8_1_Test_Evaluation/Company_Address_Date_Test_Evaluation/"
        "company_address_date_test_report.txt"
    ),
    Path(
        "Output/NLP_Entity_Extraction/"
        "V8_1_Test_Evaluation/Date_Error_Source_Analysis/"
        "manual_visual_date_error_review_report.txt"
    ),
    Path(
        "Output/NLP_Entity_Extraction/"
        "Company_Address_Error_Source_Analysis/"
        "company_address_error_source_report.txt"
    )
]

# ============================================================
# 5. BUILD FINAL REPORT
# ============================================================

lines = []

def add(text=""):
    lines.append(str(text))

def section(title):
    add()
    add("=" * 75)
    add(title)
    add("=" * 75)

add("INTELLIGENT DOCUMENT UNDERSTANDING")
add("FINAL CONSOLIDATED EVALUATION REPORT")
add()
add("Project: Intelligent Document Understanding Framework")
add("Dataset: SROIE Receipt Dataset")
add("Evaluation split: 361 test receipts")
add("Report generated: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
add()
add(
    "This report consolidates the completed OCR and entity extraction "
    "experiments. The reported results are based on previously completed "
    "evaluations. No new OCR processing or model training is performed "
    "by this script."
)

# ------------------------------------------------------------
# OCR EVALUATION
# ------------------------------------------------------------

section("1. OCR EVALUATION")

add("The OCR evaluation compared preprocessing configurations.")
add()
add("Baseline grayscale OCR average WER: 43.73%")
add("Grayscale with Tesseract PSM 6 average WER: 39.71%")
add("Absolute improvement: approximately 4.01 percentage points")
add()
add("PSM 6 comparison across 361 test receipts:")
add("Improved receipts: 188")
add("Worsened receipts: 137")
add("Unchanged receipts: 36")
add()
add(
    "PSM 6 achieved the lowest average WER among the tested "
    "preprocessing configurations. Other tested approaches, including "
    "enhanced preprocessing, adaptive thresholding and Otsu thresholding, "
    "did not outperform the selected configuration."
)
add()
add("OCR confidence analysis:")
add("Mean confidence: 73.12")
add("Median confidence: 75.35")
add("Mean WER: 39.71%")
add("Pearson confidence-WER correlation: -0.7590")
add("Spearman confidence-WER correlation: -0.6908")
add("Empty OCR outputs: 4")
add()
add(
    "OCR confidence is a heuristic indicator and should not be interpreted "
    "as a calibrated probability of transcription correctness."
)

# ------------------------------------------------------------
# ENTITY EXTRACTION
# ------------------------------------------------------------

section("2. ENTITY EXTRACTION TEST PERFORMANCE")

add(
    f"{'Entity':<12} {'Valid GT':>10} {'Exact':>10} "
    f"{'Errors':>10} {'Accuracy':>12}"
)
add("-" * 60)

for item in entity_metrics:
    add(
        f"{item['Entity']:<12} "
        f"{item['Valid_Ground_Truth']:>10} "
        f"{item['Exact_Matches']:>10} "
        f"{item['Errors']:>10} "
        f"{item['Accuracy_Percent']:>11.2f}%"
    )

add()
add(
    "Company exact-match accuracy: 35.46%. "
    "The system correctly extracted 128 of 361 valid company annotations."
)
add(
    "Address exact-match accuracy: 33.52%. "
    "The system correctly extracted 121 of 361 valid address annotations."
)
add(
    "Date exact-match accuracy: 74.93%. "
    "Date evaluation excluded 10 records without valid date ground truth."
)
add(
    "Total exact-match accuracy: 65.65%. "
    "The final V8.1 configuration correctly extracted 237 of 361 totals."
)

# ------------------------------------------------------------
# V8.1 COMPARISON
# ------------------------------------------------------------

section("3. FINAL TOTAL EXTRACTION: V8.1 COMPARISON")

add("V3 baseline Total exact matches: 196 / 361")
add("V3 baseline accuracy: 54.29%")
add()
add("V8.1 Total exact matches: 237 / 361")
add("V8.1 accuracy: 65.65%")
add()
add("Net increase in exact matches: 41")
add("Accuracy improvement: 11.36 percentage points")
add()
add("Transition analysis:")
add("Both versions correct: 191")
add("Both versions incorrect: 119")
add("V3 correct, V8.1 incorrect: 5")
add("V3 incorrect, V8.1 correct: 46")
add()
add(
    "V8.1 was retained as the final Total extraction configuration. "
    "The test results were used for evaluation and error analysis, "
    "not for further model tuning."
)

# ------------------------------------------------------------
# COMPANY AND ADDRESS DIAGNOSTICS
# ------------------------------------------------------------

section("4. COMPANY AND ADDRESS ERROR-SOURCE ANALYSIS")

add("ADDRESS ERROR CATEGORIES")
add("-" * 50)

for item in diagnostics:
    if item["Entity"] == "Address":
        add(
            f"{item['Diagnostic_Category']}: "
            f"{item['Receipt_Count']} "
            f"({item['Percentage']:.2f}%)"
        )

add()
add("COMPANY ERROR CATEGORIES")
add("-" * 50)

for item in diagnostics:
    if item["Entity"] == "Company":
        add(
            f"{item['Diagnostic_Category']}: "
            f"{item['Receipt_Count']} "
            f"({item['Percentage']:.2f}%)"
        )

add()
add(
    "For Address, 218 of 240 errors (90.83%) had strong or partial "
    "OCR support according to the diagnostic similarity categories."
)
add(
    "For Company, 199 of 233 errors (85.41%) had strong or partial "
    "OCR support according to the diagnostic similarity categories."
)
add()
add(
    "These categories are diagnostic indicators. Similarity alone does "
    "not prove that the complete correct entity was available in OCR or "
    "that the extraction algorithm was solely responsible."
)

# ------------------------------------------------------------
# DATE ERROR ANALYSIS
# ------------------------------------------------------------

section("5. DATE ERROR INVESTIGATION")

add("Date test records with valid ground truth: 351")
add("Correct date predictions: 263")
add("Incorrect or missing date predictions: 88")
add("Incorrect non-empty predictions manually reviewed: 16")
add()
add("Manual visual review of the 16 incorrect non-empty predictions:")
add("OCR recognition errors: 13 (81.25%)")
add("Candidate selection errors: 2 (12.50%)")
add("OCR or image quality issue: 1 (6.25%)")
add()
add(
    "The visual investigation suggests that many incorrect date values "
    "originated from character recognition errors, while a smaller number "
    "were associated with selecting an incorrect date candidate."
)
add(
    "One visual classification involved some uncertainty because the "
    "printed date was partly obscured."
)
add(
    "The remaining date errors include missing predictions and cases "
    "that were not part of the 16 manually reviewed non-empty errors."
)

# ------------------------------------------------------------
# LIMITATIONS
# ------------------------------------------------------------

section("6. PROJECT LIMITATIONS")

limitations = [
    "Company and Address exact-match performance remains relatively low.",
    "OCR character recognition errors affect downstream entity extraction.",
    "Multiple company names and address-like strings can create candidate-selection ambiguity.",
    "Address extraction may return incomplete text or omit important components.",
    "Date extraction can be affected by visually similar characters and competing date candidates.",
    "OCR confidence is not a calibrated probability of correctness.",
    "Similarity-based diagnostic categories are not definitive root-cause labels.",
    "The evaluation uses the SROIE receipt dataset and may not generalize to all document types.",
    "The test set was used for final evaluation rather than iterative model tuning."
]

for number, limitation in enumerate(limitations, start=1):
    add(f"{number}. {limitation}")

# ------------------------------------------------------------
# FINAL CONCLUSION
# ------------------------------------------------------------

section("7. FINAL CONCLUSION")

add(
    "The project developed and evaluated an Intelligent Document "
    "Understanding framework for extracting structured information "
    "from scanned receipts."
)
add()
add(
    "The OCR experiments identified grayscale preprocessing with "
    "Tesseract PSM 6 as the best-performing tested configuration, "
    "achieving an average WER of 39.71% on the 361-receipt test set."
)
add()
add(
    "Among the evaluated entities, Date achieved the highest exact-match "
    "accuracy at 74.93%, followed by Total at 65.65%. Company and Address "
    "achieved 35.46% and 33.52%, respectively."
)
add()
add(
    "The V8.1 Total extraction configuration improved exact-match "
    "accuracy by 11.36 percentage points compared with the V3 baseline."
)
add()
add(
    "Error-source investigations showed that downstream entity selection, "
    "incomplete extraction and OCR recognition quality all contribute "
    "to system errors."
)
add()
add(
    "Future work can investigate stronger layout-aware extraction, "
    "more robust candidate ranking, improved address reconstruction, "
    "and deep learning-based document understanding methods."
)
add()
add(
    "Overall, the experiments demonstrate the potential of combining "
    "computer vision, OCR and NLP-based extraction while highlighting "
    "the challenges of achieving reliable structured information "
    "extraction from scanned receipts."
)

# ------------------------------------------------------------
# SOURCE FILE CHECK
# ------------------------------------------------------------

section("8. EXISTING SOURCE REPORT AVAILABILITY")

for relative_path in source_files:
    full_path = BASE_DIR / relative_path
    status = "FOUND" if full_path.exists() else "NOT FOUND"
    add(f"{status}: {relative_path}")

# ------------------------------------------------------------
# WRITE REPORT
# ------------------------------------------------------------

REPORT_PATH.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("=" * 75)
print("FINAL CONSOLIDATED EVALUATION REPORT GENERATED")
print("=" * 75)
print()
print("Output directory:")
print(OUTPUT_DIR)
print()
print("Generated files:")
print("1.", REPORT_PATH.name)
print("2.", METRICS_PATH.name)
print("3.", DIAGNOSTICS_PATH.name)
print()
print("Entity results:")

for item in entity_metrics:
    print(
        f"{item['Entity']}: "
        f"{item['Exact_Matches']}/{item['Valid_Ground_Truth']} "
        f"({item['Accuracy_Percent']:.2f}%)"
    )

print()
print("Please inspect the report and verify the source-file availability list.")
print("=" * 75)