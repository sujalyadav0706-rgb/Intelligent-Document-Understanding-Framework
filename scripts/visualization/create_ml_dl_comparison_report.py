
import os
import re
import json
import pandas as pd

# ============================================================
# ML VS DEEP LEARNING COMPARISON REPORT
# ============================================================

ML_DIR = os.path.join(
    "Output",
    "NLP_Entity_Extraction",
    "Machine_Learning_Baseline_V1"
)

CNN_DIR = os.path.join(
    "Output",
    "Deep_Learning",
    "Character_CNN_Baseline_V2"
)

OUTPUT_DIR = os.path.join(
    "Output",
    "Explainable_AI",
    "ML_DL_Comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = ["Address", "Company", "Date", "Other", "Total"]


def extract_class_metrics(report_path):

    metrics = {}

    pattern = re.compile(
        r"^\s*(Address|Company|Date|Other|Total)"
        r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$"
    )

    with open(report_path, "r", encoding="utf-8") as file:

        for line in file:

            match = pattern.match(line)

            if match:

                class_name = match.group(1)

                metrics[class_name] = {
                    "precision": float(match.group(2)),
                    "recall": float(match.group(3)),
                    "f1": float(match.group(4)),
                    "support": int(match.group(5))
                }

    missing = set(CLASSES) - set(metrics)

    if missing:
        raise ValueError(
            f"Missing class metrics in {report_path}: {missing}"
        )

    return metrics


def extract_macro_metrics(report_path):

    pattern = re.compile(
        r"^\s*macro avg\s+"
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$",
        re.MULTILINE
    )

    with open(report_path, "r", encoding="utf-8") as file:
        content = file.read()

    match = pattern.search(content)

    if not match:
        raise ValueError(
            f"Macro metrics not found in {report_path}"
        )

    return {
        "macro_precision": float(match.group(1)),
        "macro_recall": float(match.group(2)),
        "macro_f1": float(match.group(3))
    }


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    print("=" * 70)
    print("MACHINE LEARNING VS DEEP LEARNING COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD EXISTING RESULTS
    # --------------------------------------------------------

    print("\nLoading existing experiment results...")

    ml_summary = load_json(
        os.path.join(ML_DIR, "ml_baseline_summary.json")
    )

    cnn_summary = load_json(
        os.path.join(CNN_DIR, "character_cnn_summary.json")
    )

    ml_report_path = os.path.join(
        ML_DIR,
        "ml_baseline_evaluation_report.txt"
    )

    cnn_report_path = os.path.join(
        CNN_DIR,
        "character_cnn_evaluation_report.txt"
    )

    ml_class = extract_class_metrics(ml_report_path)
    cnn_class = extract_class_metrics(cnn_report_path)

    ml_macro = extract_macro_metrics(ml_report_path)

    # --------------------------------------------------------
    # VALIDATE EXPERIMENT SETUP
    # --------------------------------------------------------

    if ml_summary["validation_candidates"] != (
        cnn_summary["validation_candidates"]
    ):
        raise ValueError(
            "Validation candidate counts do not match."
        )

    if ml_summary["validation_receipts"] != (
        cnn_summary["validation_receipts"]
    ):
        raise ValueError(
            "Validation receipt counts do not match."
        )

    print("ML and CNN validation sizes match.")
    print(
        "Validation candidates:",
        ml_summary["validation_candidates"]
    )
    print(
        "Validation receipts:",
        ml_summary["validation_receipts"]
    )

    # --------------------------------------------------------
    # OVERALL COMPARISON
    # --------------------------------------------------------

    overall_rows = []

    metric_names = [
        ("accuracy", "Accuracy"),
        ("weighted_precision", "Weighted Precision"),
        ("weighted_recall", "Weighted Recall"),
        ("weighted_f1", "Weighted F1")
    ]

    for key, label in metric_names:

        ml_value = ml_summary[key]
        cnn_value = cnn_summary[key]

        overall_rows.append({
            "Metric": label,
            "ML_SGD": ml_value,
            "Character_CNN": cnn_value,
            "CNN_Minus_ML": cnn_value - ml_value,
            "Better_Model": (
                "CNN" if cnn_value > ml_value
                else "ML" if ml_value > cnn_value
                else "Equal"
            )
        })

    overall_rows.append({
        "Metric": "Macro Precision",
        "ML_SGD": ml_macro["macro_precision"],
        "Character_CNN": cnn_summary["macro_precision"],
        "CNN_Minus_ML": (
            cnn_summary["macro_precision"]
            - ml_macro["macro_precision"]
        ),
        "Better_Model": (
            "CNN"
            if cnn_summary["macro_precision"] > ml_macro["macro_precision"]
            else "ML"
        )
    })

    overall_rows.append({
        "Metric": "Macro Recall",
        "ML_SGD": ml_macro["macro_recall"],
        "Character_CNN": cnn_summary["macro_recall"],
        "CNN_Minus_ML": (
            cnn_summary["macro_recall"]
            - ml_macro["macro_recall"]
        ),
        "Better_Model": (
            "CNN"
            if cnn_summary["macro_recall"] > ml_macro["macro_recall"]
            else "ML"
        )
    })

    overall_rows.append({
        "Metric": "Macro F1",
        "ML_SGD": ml_macro["macro_f1"],
        "Character_CNN": cnn_summary["macro_f1"],
        "CNN_Minus_ML": (
            cnn_summary["macro_f1"] - ml_macro["macro_f1"]
        ),
        "Better_Model": (
            "CNN"
            if cnn_summary["macro_f1"] > ml_macro["macro_f1"]
            else "ML"
        )
    })

    overall_df = pd.DataFrame(overall_rows)

    overall_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ml_dl_overall_comparison.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # CLASS-WISE COMPARISON
    # --------------------------------------------------------

    class_rows = []

    for class_name in CLASSES:

        ml_values = ml_class[class_name]
        cnn_values = cnn_class[class_name]

        class_rows.append({
            "Entity_Class": class_name,
            "ML_Precision": ml_values["precision"],
            "CNN_Precision": cnn_values["precision"],
            "ML_Recall": ml_values["recall"],
            "CNN_Recall": cnn_values["recall"],
            "ML_F1": ml_values["f1"],
            "CNN_F1": cnn_values["f1"],
            "F1_Difference_CNN_Minus_ML": (
                cnn_values["f1"] - ml_values["f1"]
            ),
            "ML_Support": ml_values["support"],
            "CNN_Support": cnn_values["support"],
            "Better_Model": (
                "CNN"
                if cnn_values["f1"] > ml_values["f1"]
                else "ML"
                if ml_values["f1"] > cnn_values["f1"]
                else "Equal"
            )
        })

    class_df = pd.DataFrame(class_rows)

    class_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ml_dl_classwise_comparison.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # COMPARISON SUMMARY JSON
    # --------------------------------------------------------

    comparison_summary = {
        "comparison": "SGD Logistic Regression vs Character CNN",
        "validation_candidates": ml_summary["validation_candidates"],
        "validation_receipts": ml_summary["validation_receipts"],
        "training_receipts": ml_summary["training_receipts"],
        "ml_method": ml_summary["method"],
        "cnn_method": cnn_summary["model"],
        "ml_accuracy": ml_summary["accuracy"],
        "cnn_accuracy": cnn_summary["accuracy"],
        "ml_weighted_f1": ml_summary["weighted_f1"],
        "cnn_weighted_f1": cnn_summary["weighted_f1"],
        "ml_macro_f1": ml_macro["macro_f1"],
        "cnn_macro_f1": cnn_summary["macro_f1"],
        "class_wise_f1": {
            name: {
                "ML": ml_class[name]["f1"],
                "CNN": cnn_class[name]["f1"]
            }
            for name in CLASSES
        },
        "weak_label_limitation": True,
        "candidate_level_evaluation": True,
        "receipt_level_end_to_end_evaluation": False,
        "interpretation": (
            "Both models were evaluated on the same held-out "
            "candidate dataset. Metrics measure agreement with "
            "automatically generated weak labels."
        )
    }

    with open(
        os.path.join(
            OUTPUT_DIR,
            "ml_dl_comparison_summary.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(comparison_summary, file, indent=4)

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "ml_dl_comparison_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MACHINE LEARNING VS DEEP LEARNING COMPARISON\n"
        )
        file.write("=" * 70 + "\n\n")

        file.write("EXPERIMENT CONFIGURATION\n")
        file.write("-" * 70 + "\n")

        file.write(
            f"ML model: {ml_summary['method']}\n"
        )

        file.write(
            f"DL model: {cnn_summary['model']}\n"
        )

        file.write(
            f"Training receipts: {ml_summary['training_receipts']}\n"
        )

        file.write(
            f"Validation receipts: {ml_summary['validation_receipts']}\n"
        )

        file.write(
            f"Validation candidates: "
            f"{ml_summary['validation_candidates']}\n\n"
        )

        file.write("OVERALL PERFORMANCE\n")
        file.write("-" * 70 + "\n")

        for _, row in overall_df.iterrows():

            file.write(
                f"{row['Metric']}: "
                f"ML={row['ML_SGD']:.4f}, "
                f"CNN={row['Character_CNN']:.4f}, "
                f"Difference={row['CNN_Minus_ML']:+.4f}\n"
            )

        file.write("\nCLASS-WISE PERFORMANCE\n")
        file.write("-" * 70 + "\n")

        for _, row in class_df.iterrows():

            file.write(
                f"\n{row['Entity_Class']}\n"
            )

            file.write(
                f"ML F1: {row['ML_F1']:.2f}\n"
            )

            file.write(
                f"CNN F1: {row['CNN_F1']:.2f}\n"
            )

            file.write(
                f"Better model: {row['Better_Model']}\n"
            )

        file.write("\nRESEARCH INTERPRETATION\n")
        file.write("-" * 70 + "\n")

        file.write(
            "The Character CNN achieved slightly higher overall "
            "accuracy and weighted F1 than SGD Logistic Regression.\n"
        )

        file.write(
            "However, performance varied by entity class. "
            "Neither model dominated every class.\n"
        )

        file.write(
            "The Other class represents the majority of validation "
            "candidates and influences weighted metrics substantially.\n"
        )

        file.write(
            "The CNN used majority-class downsampling during training, "
            "while the complete validation dataset was retained.\n"
        )

        file.write(
            "Both experiments used weak labels generated through "
            "approximate matching against training annotations.\n"
        )

        file.write(
            "Therefore, these results represent candidate-level "
            "classification performance against weak labels. "
            "They are not end-to-end receipt entity extraction accuracy.\n"
        )

        file.write(
            "These results must not be directly compared with "
            "V8.1 rule-based test-set exact-match metrics.\n"
        )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nOVERALL COMPARISON")
    print(overall_df.round(4).to_string(index=False))

    print("\nCLASS-WISE COMPARISON")
    print(class_df.round(4).to_string(index=False))

    print("\nCOMPARISON REPORT COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    for filename in [
        "ml_dl_overall_comparison.csv",
        "ml_dl_classwise_comparison.csv",
        "ml_dl_comparison_report.txt",
        "ml_dl_comparison_summary.json"
    ]:
        print("-", filename)

    print("\nOutput folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
