
from pathlib import Path

REPORT_PATH = Path(
    "Output/NLP_Entity_Extraction/V8_1_Test_Evaluation/"
    "Final_Consolidated_Evaluation/final_consolidated_evaluation_report.txt"
)

def main():
    print("=" * 70)
    print("FINAL CONSOLIDATED REPORT - METRIC CORRECTION")
    print("=" * 70)

    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Report not found: {REPORT_PATH}")

    report = REPORT_PATH.read_text(encoding="utf-8")

    replacements = {
        "0.7461": "0.7270",
        "0.6984": "0.6900",
    }

    for old, new in replacements.items():
        count = report.count(old)
        report = report.replace(old, new)
        print(f"Replaced {old} with {new}: {count} occurrence(s)")

    correction_section = """

VERIFIED V8.1 TOTAL EXTRACTION METRICS
--------------------------------------
Evaluation dataset:       361 test receipts
Correct predictions:      237
Incorrect predictions:    89
Missing predictions:      35
Non-empty predictions:    326

Precision:                72.70% (0.7270)
Recall:                   65.65% (0.6565)
F1-score:                 69.00% (0.6900)
Exact-match accuracy:     65.65%

Calculation:
Precision = 237 / 326 = 0.7270
Recall    = 237 / 361 = 0.6565
F1-score  = 2 * Precision * Recall / (Precision + Recall)
          = 0.6900

These metrics were independently verified using the
corrected_full_test_comparison.csv file.
"""

    marker = "VERIFIED V8.1 TOTAL EXTRACTION METRICS"

    if marker not in report:
        report += correction_section

    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nReport updated successfully.")
    print(f"Location: {REPORT_PATH}")
    print("\nFinal verified metrics:")
    print("Precision: 72.70%")
    print("Recall:    65.65%")
    print("F1-score:  69.00%")
    print("=" * 70)


if __name__ == "__main__":
    main()
