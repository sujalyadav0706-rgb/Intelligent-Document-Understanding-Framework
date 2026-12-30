
from pathlib import Path
import csv

BASE = Path("Output/NLP_Entity_Extraction/V8_1_Test_Evaluation")

SOURCE = BASE / "Corrected_Test_Evaluation" / "corrected_full_test_comparison.csv"

SUMMARY = (
    BASE / "Final_Consolidated_Evaluation"
    / "final_entity_performance_summary.csv"
)

REPORT = (
    BASE / "Final_Consolidated_Evaluation"
    / "final_consolidated_evaluation_report.txt"
)


def calculate_metrics():
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))

    total = len(records)

    correct = sum(
        row["V8_1_Correct"].strip().lower() == "true"
        for row in records
    )

    missing = sum(
        row["V8_1_Missing"].strip().lower() == "true"
        for row in records
    )

    non_empty = total - missing
    incorrect = non_empty - correct
    errors = total - correct

    precision = correct / non_empty
    recall = correct / total
    f1 = 2 * precision * recall / (precision + recall)
    accuracy = correct / total * 100

    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "missing": missing,
        "errors": errors,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def update_summary(metrics):
    with SUMMARY.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    for row in rows:
        if row["Entity"].strip().lower() == "total":
            row["Valid_Ground_Truth"] = str(metrics["total"])
            row["Exact_Matches"] = str(metrics["correct"])
            row["Errors"] = str(metrics["errors"])
            row["Accuracy_Percent"] = f'{metrics["accuracy"]:.2f}'
            row["Precision"] = f'{metrics["precision"]:.4f}'
            row["Recall"] = f'{metrics["recall"]:.4f}'
            row["F1_Score"] = f'{metrics["f1"]:.4f}'

    with SUMMARY.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def update_report(metrics):
    report = REPORT.read_text(encoding="utf-8")

    old_table_row = (
        "Total               361        237        124       65.65%"
    )

    new_table_row = (
        f'Total               {metrics["total"]:3d}'
        f'        {metrics["correct"]:3d}'
        f'        {metrics["errors"]:3d}'
        f'       {metrics["accuracy"]:.2f}%'
    )

    if old_table_row in report:
        report = report.replace(old_table_row, new_table_row)

    verification = f"""

FINAL VERIFIED V8.1 TOTAL METRICS
--------------------------------
Test receipts:             {metrics["total"]}
Correct predictions:      {metrics["correct"]}
Incorrect predictions:    {metrics["incorrect"]}
Missing predictions:      {metrics["missing"]}
Total errors:             {metrics["errors"]}

Precision:                {metrics["precision"]:.4f}
Recall:                   {metrics["recall"]:.4f}
F1-score:                 {metrics["f1"]:.4f}
Exact-match accuracy:     {metrics["accuracy"]:.2f}%

Precision = {metrics["correct"]} / {metrics["total"] - metrics["missing"]}
Recall = {metrics["correct"]} / {metrics["total"]}
F1-score = 2 * Precision * Recall / (Precision + Recall)

Source:
Corrected_Test_Evaluation/corrected_full_test_comparison.csv
"""

    marker = "FINAL VERIFIED V8.1 TOTAL METRICS"

    if marker in report:
        report = report.split(marker)[0].rstrip() + "\n" + verification
    else:
        report = report.rstrip() + "\n" + verification

    REPORT.write_text(report, encoding="utf-8")


def main():
    print("=" * 70)
    print("FINAL PROJECT METRIC CONSISTENCY CORRECTION")
    print("=" * 70)

    for path in (SOURCE, SUMMARY, REPORT):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    metrics = calculate_metrics()

    print("\nMetrics calculated from original test records:")
    for key, value in metrics.items():
        print(f"{key:15}: {value}")

    update_summary(metrics)
    update_report(metrics)

    print("\nBoth consolidated files updated.")

    print("\nFINAL VERIFIED VALUES")
    print(f'Precision: {metrics["precision"]:.4f}')
    print(f'Recall:    {metrics["recall"]:.4f}')
    print(f'F1-score:  {metrics["f1"]:.4f}')
    print(f'Accuracy:  {metrics["accuracy"]:.2f}%')

    print("\nCompleted successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
