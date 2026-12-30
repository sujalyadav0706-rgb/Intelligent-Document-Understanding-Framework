
import os
import json
import joblib
import numpy as np
import pandas as pd

# ============================================================
# EXPLAINABLE AI - ML COEFFICIENT ANALYSIS
# ============================================================

MODEL_PATH = os.path.join(
    "Output",
    "NLP_Entity_Extraction",
    "Machine_Learning_Baseline_V1",
    "ml_entity_classifier_sgd.joblib"
)

OUTPUT_DIR = os.path.join(
    "Output",
    "Explainable_AI",
    "ML_Coefficient_Analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

NUMERIC_FEATURE_NAMES = [
    "char_count",
    "word_count",
    "digit_ratio",
    "uppercase_ratio",
    "Window_Size",
    "position",
    "date_flag",
    "amount_flag",
    "currency_flag",
    "address_flag",
    "company_flag"
]


def main():

    print("=" * 70)
    print("EXPLAINABLE AI - ML COEFFICIENT ANALYSIS")
    print("=" * 70)

    print("\nLoading trained ML model...")

    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    vectorizer = saved["vectorizer"]
    scaler = saved["scaler"]

    classes = list(model.classes_)

    numeric_count = saved["numeric_feature_count"]

    if numeric_count != len(NUMERIC_FEATURE_NAMES):
        raise ValueError(
            f"Expected 11 numeric features, found {numeric_count}"
        )

    feature_names = vectorizer.get_feature_names_out()

    coefficients = model.coef_

    text_feature_count = len(feature_names)

    print("Classes:", classes)
    print("Text features:", text_feature_count)
    print("Numeric features:", numeric_count)
    print("Coefficient matrix:", coefficients.shape)

    if coefficients.shape[1] != (
        text_feature_count + numeric_count
    ):
        raise ValueError("Feature and coefficient dimensions do not match.")

    # --------------------------------------------------------
    # CHARACTER TF-IDF COEFFICIENTS
    # --------------------------------------------------------

    text_coefficients = coefficients[:, :text_feature_count]

    numeric_coefficients = coefficients[:, text_feature_count:]

    positive_rows = []
    negative_rows = []

    for class_index, class_name in enumerate(classes):

        values = text_coefficients[class_index]

        positive_indices = np.argsort(values)[-20:][::-1]
        negative_indices = np.argsort(values)[:20]

        for rank, index in enumerate(positive_indices, 1):

            positive_rows.append({
                "Class": class_name,
                "Rank": rank,
                "Character_Ngram": feature_names[index],
                "Coefficient": float(values[index])
            })

        for rank, index in enumerate(negative_indices, 1):

            negative_rows.append({
                "Class": class_name,
                "Rank": rank,
                "Character_Ngram": feature_names[index],
                "Coefficient": float(values[index])
            })

    pd.DataFrame(positive_rows).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "top_positive_character_features.csv"
        ),
        index=False
    )

    pd.DataFrame(negative_rows).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "top_negative_character_features.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # NUMERIC FEATURE COEFFICIENTS
    # --------------------------------------------------------

    numeric_rows = []

    for class_index, class_name in enumerate(classes):

        for feature_index, feature_name in enumerate(
            NUMERIC_FEATURE_NAMES
        ):

            numeric_rows.append({
                "Class": class_name,
                "Feature": feature_name,
                "Coefficient": float(
                    numeric_coefficients[
                        class_index,
                        feature_index
                    ]
                ),
                "Interpretation": (
                    "Supports this class"
                    if numeric_coefficients[
                        class_index,
                        feature_index
                    ] > 0
                    else "Opposes this class"
                )
            })

    numeric_df = pd.DataFrame(numeric_rows)

    numeric_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "numeric_feature_coefficients.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY BY CLASS
    # --------------------------------------------------------

    summary_rows = []

    for class_index, class_name in enumerate(classes):

        values = text_coefficients[class_index]

        summary_rows.append({
            "Class": class_name,
            "Maximum_Positive_Text_Coefficient": float(
                np.max(values)
            ),
            "Minimum_Negative_Text_Coefficient": float(
                np.min(values)
            ),
            "Mean_Text_Coefficient": float(
                np.mean(values)
            ),
            "Maximum_Absolute_Text_Coefficient": float(
                np.max(np.abs(values))
            )
        })

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "coefficient_summary_by_class.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # MODEL METADATA
    # --------------------------------------------------------

    metadata = {
        "model_type": type(model).__name__,
        "vectorizer_type": type(vectorizer).__name__,
        "scaler_type": type(scaler).__name__,
        "classes": classes,
        "text_feature_count": int(text_feature_count),
        "numeric_feature_count": int(numeric_count),
        "numeric_feature_names": NUMERIC_FEATURE_NAMES,
        "total_feature_count": int(coefficients.shape[1]),
        "coefficient_shape": list(coefficients.shape),
        "interpretation_note": (
            "Positive coefficients support the corresponding "
            "class decision score; negative coefficients oppose it. "
            "They are not probabilities or causal explanations. "
            "Numeric features were scaled using MaxAbsScaler."
        )
    }

    with open(
        os.path.join(OUTPUT_DIR, "xai_model_metadata.json"),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "xai_coefficient_analysis_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("EXPLAINABLE AI - ML COEFFICIENT ANALYSIS\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Model: {type(model).__name__}\n")
        file.write(f"Classes: {classes}\n")
        file.write(f"Text features: {text_feature_count}\n")
        file.write(f"Numeric features: {numeric_count}\n")
        file.write(f"Total features: {coefficients.shape[1]}\n\n")

        file.write("NUMERIC FEATURE DEFINITIONS\n")
        file.write("-" * 65 + "\n")

        for index, name in enumerate(NUMERIC_FEATURE_NAMES, 1):
            file.write(f"{index}. {name}\n")

        file.write("\nNUMERIC COEFFICIENTS BY CLASS\n")
        file.write("-" * 65 + "\n")

        for class_name in classes:

            file.write(f"\nCLASS: {class_name}\n")

            subset = numeric_df[
                numeric_df["Class"] == class_name
            ]

            for _, row in subset.iterrows():

                file.write(
                    f"{row['Feature']}: "
                    f"{row['Coefficient']:.6f} "
                    f"({row['Interpretation']})\n"
                )

        file.write("\nINTERPRETATION LIMITATIONS\n")
        file.write("-" * 65 + "\n")

        file.write(
            "Coefficients represent contributions to linear "
            "class decision scores, not probabilities.\n"
        )

        file.write(
            "Positive coefficients support a class relative "
            "to competing classes; negative coefficients "
            "oppose it.\n"
        )

        file.write(
            "Numeric coefficients apply to scaled features "
            "because MaxAbsScaler was used.\n"
        )

        file.write(
            "This is a global model-level explanation, not "
            "an explanation of an individual prediction.\n"
        )

    print("\nXAI analysis completed successfully.")

    print("\nGenerated files:")
    print("1. top_positive_character_features.csv")
    print("2. top_negative_character_features.csv")
    print("3. numeric_feature_coefficients.csv")
    print("4. coefficient_summary_by_class.csv")
    print("5. xai_model_metadata.json")
    print("6. xai_coefficient_analysis_report.txt")

    print("\nOutput folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
