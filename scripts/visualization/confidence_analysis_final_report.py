
import os
import pandas as pd

BASE_DIR = "Output/PSM6_All/Confidence_Analysis"

FILES = {
    "confidence": os.path.join(
        BASE_DIR, "ocr_confidence_results.csv"
    ),
    "groups": os.path.join(
        BASE_DIR,
        "Confidence_vs_WER",
        "confidence_group_analysis.csv"
    ),
    "high_error": os.path.join(
        BASE_DIR,
        "Confidence_vs_WER",
        "high_confidence_high_error_receipts.csv"
    ),
    "missing": os.path.join(
        BASE_DIR,
        "Missing_Confidence_Investigation",
        "missing_confidence_summary.csv"
    ),
    "quality": os.path.join(
        BASE_DIR,
        "Missing_Confidence_Investigation",
        "missing_receipts_image_quality.csv"
    ),
    "psm": os.path.join(
        BASE_DIR,
        "Missing_Confidence_Investigation",
        "PSM_Comparison",
        "psm_comparison_results.csv"
    ),
    "correlation_summary": os.path.join(
        BASE_DIR,
        "Confidence_vs_WER",
        "confidence_vs_wer_summary.txt"
    )
}

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Final_Confidence_Report"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_csv(path, description):
    if not os.path.exists(path):
        print("WARNING: Missing file:", description)
        print(path)
        return None

    print("Loaded:", description)
    return pd.read_csv(path)


print("=" * 75)
print("FINAL OCR CONFIDENCE ANALYSIS REPORT")
print("=" * 75)

confidence = load_csv(
    FILES["confidence"], "OCR confidence results"
)

groups = load_csv(
    FILES["groups"], "Confidence groups"
)

high_error = load_csv(
    FILES["high_error"], "High-confidence high-error receipts"
)

missing = load_csv(
    FILES["missing"], "Missing-confidence investigation"
)

quality = load_csv(
    FILES["quality"], "Missing receipt image quality"
)

psm = load_csv(
    FILES["psm"], "Missing receipt PSM comparison"
)

if confidence is None:
    raise FileNotFoundError(
        "Main confidence CSV is missing."
    )

total = len(confidence)

valid = confidence.dropna(
    subset=["Mean_Confidence", "WER"]
)

missing_rows = confidence[
    confidence["Mean_Confidence"].isna()
]

mean_confidence = valid["Mean_Confidence"].mean()
median_confidence = valid["Mean_Confidence"].median()
average_wer = confidence["WER"].mean()

low_confidence_words = (
    confidence["Low_Confidence_Words"].sum()
    if "Low_Confidence_Words" in confidence.columns
    else None
)

high_confidence_words = (
    confidence["High_Confidence_Words"].sum()
    if "High_Confidence_Words" in confidence.columns
    else None
)

report = []

report.append("=" * 75)
report.append("FINAL OCR CONFIDENCE ANALYSIS")
report.append("=" * 75)

report.append("\n1. DATASET OVERVIEW")
report.append("-" * 50)
report.append(f"Total receipts: {total}")
report.append(f"Receipts with valid confidence: {len(valid)}")
report.append(f"Receipts without confidence: {len(missing_rows)}")
report.append(f"Mean confidence: {mean_confidence:.2f}")
report.append(f"Median confidence: {median_confidence:.2f}")
report.append(f"Average WER: {average_wer:.2f}%")

report.append("\n2. WORD CONFIDENCE STATISTICS")
report.append("-" * 50)

if low_confidence_words is not None:
    report.append(
        f"Low-confidence words: {int(low_confidence_words)}"
    )

if high_confidence_words is not None:
    report.append(
        f"High-confidence words: {int(high_confidence_words)}"
    )

report.append("\n3. CONFIDENCE GROUP ANALYSIS")
report.append("-" * 50)

if groups is not None:
    report.append(groups.to_string(index=False))
else:
    report.append("Confidence group file unavailable.")

report.append("\n4. CONFIDENCE AND WER CORRELATION")
report.append("-" * 50)

if os.path.exists(FILES["correlation_summary"]):
    with open(
        FILES["correlation_summary"],
        "r",
        encoding="utf-8"
    ) as f:
        report.append(f.read())
else:
    report.append("Correlation summary unavailable.")

report.append("\n5. HIGH-CONFIDENCE, HIGH-ERROR RECEIPTS")
report.append("-" * 50)

if high_error is not None:
    report.append(high_error.to_string(index=False))
else:
    report.append("High-error receipt file unavailable.")

report.append("\n6. MISSING-CONFIDENCE RECEIPTS")
report.append("-" * 50)

if missing is not None:
    report.append(missing.to_string(index=False))
else:
    report.append("Missing-confidence investigation unavailable.")

report.append("\n7. IMAGE QUALITY INVESTIGATION")
report.append("-" * 50)

if quality is not None:
    report.append(quality.to_string(index=False))
else:
    report.append("Image quality results unavailable.")

report.append("\n8. ALTERNATE PSM INVESTIGATION")
report.append("-" * 50)

if psm is not None:
    report.append(psm.to_string(index=False))
else:
    report.append("PSM comparison unavailable.")

report.append("\n9. RESEARCH INTERPRETATION")
report.append("-" * 50)

report.append(
    "OCR confidence showed a strong negative association with WER "
    "in the receipts with valid confidence measurements."
)

report.append(
    "This indicates that lower OCR confidence was generally "
    "associated with higher word recognition error."
)

report.append(
    "However, confidence scores are heuristic estimates and "
    "should not be interpreted as calibrated probabilities."
)

report.append(
    "Four receipts had no valid recognized words under PSM6, "
    "so their mean confidence could not be calculated."
)

report.append(
    "Alternate page segmentation modes recovered only limited "
    "text from some of these receipts."
)

report.append(
    "Image brightness and contrast measurements suggest possible "
    "low-contrast conditions in some receipts, but do not establish "
    "the cause of OCR failure."
)

report.append(
    "These findings support treating OCR confidence as a useful "
    "diagnostic indicator rather than a complete measure of OCR accuracy."
)

report.append("\n10. LIMITATIONS")
report.append("-" * 50)

report.append(
    "- Confidence analysis excludes receipts without valid confidence."
)

report.append(
    "- Correlation does not establish causation."
)

report.append(
    "- Tesseract confidence scores are not calibrated probabilities."
)

report.append(
    "- Image-level brightness and contrast do not directly measure "
    "text readability."
)

report.append(
    "- Findings are specific to the evaluated SROIE test receipts "
    "and experimental OCR configuration."
)

report.append("\n" + "=" * 75)
report.append("END OF REPORT")
report.append("=" * 75)

report_text = "\n".join(report)

output_file = os.path.join(
    OUTPUT_DIR,
    "final_ocr_confidence_analysis_report.txt"
)

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:
    f.write(report_text)

print("\n" + report_text)

print("\nReport successfully saved!")
print(output_file)
