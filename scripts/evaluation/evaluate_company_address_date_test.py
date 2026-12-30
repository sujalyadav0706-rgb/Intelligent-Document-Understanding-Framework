
import os
import json
import re
import importlib.util
from difflib import SequenceMatcher

import pandas as pd


# ============================================================
# COMPANY, ADDRESS AND DATE - TEST SET EVALUATION
# V6 HYBRID EXTRACTION CONFIGURATION
#
# Company : V3
# Address : V2
# Date    : V3
# Total   : Excluded (evaluated separately using V8.1)
#
# Uses existing OCR output. Does NOT rerun Tesseract.
# ============================================================


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OCR_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation",
    "OCR",
    "test_ocr_text_psm6.csv"
)

ANNOTATION_FILE = os.path.join(
    BASE_DIR,
    "Dataset",
    "Raw",
    "test",
    "annotations.jsonl"
)

V2_SCRIPT = os.path.join(
    BASE_DIR,
    "rule_based_entity_extraction_v2.py"
)

V3_SCRIPT = os.path.join(
    BASE_DIR,
    "rule_based_entity_extraction_v3.py"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "V8_1_Test_Evaluation",
    "Company_Address_Date_Test_Evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def safe_string(value):

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def normalize_text(value):

    value = safe_string(value).lower()

    value = re.sub(
        r"[^a-z0-9\s]",
        " ",
        value
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip()

    return value


def fuzzy_similarity(actual, predicted):

    actual = normalize_text(actual)
    predicted = normalize_text(predicted)

    if not actual or not predicted:
        return 0.0

    return (
        SequenceMatcher(
            None,
            actual,
            predicted
        ).ratio() * 100
    )


def load_python_module(module_name, file_path):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Required Python script not found:\n{file_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    if spec is None or spec.loader is None:

        raise ImportError(
            f"Could not load module: {file_path}"
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ============================================================
# 2. LOAD ORIGINAL V2 AND V3 EXTRACTION FUNCTIONS
# ============================================================

print("=" * 75)
print("LOADING ORIGINAL V2 AND V3 EXTRACTION FUNCTIONS")
print("=" * 75)

v2 = load_python_module(
    "original_v2_extraction",
    V2_SCRIPT
)

v3 = load_python_module(
    "original_v3_extraction",
    V3_SCRIPT
)

if not hasattr(v2, "extract_address"):

    raise AttributeError(
        "V2 extract_address() function was not found."
    )

if not hasattr(v3, "extract_company"):

    raise AttributeError(
        "V3 extract_company() function was not found."
    )

if not hasattr(v3, "extract_date"):

    raise AttributeError(
        "V3 extract_date() function was not found."
    )

if not hasattr(v3, "parse_date_candidate"):

    raise AttributeError(
        "V3 parse_date_candidate() function was not found."
    )

print("V2 Address extraction: loaded successfully")
print("V3 Company extraction: loaded successfully")
print("V3 Date extraction: loaded successfully")


# ============================================================
# 3. LOAD EXISTING TEST OCR
# ============================================================

def load_ocr_results():

    print("\nLoading existing test OCR...")

    if not os.path.exists(OCR_FILE):

        raise FileNotFoundError(
            f"Test OCR file not found:\n{OCR_FILE}"
        )

    df = pd.read_csv(
        OCR_FILE,
        dtype={"Receipt_ID": str}
    )

    required_columns = [
        "Receipt_ID",
        "OCR_Text"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing OCR columns: {missing}"
        )

    df["Receipt_ID"] = (
        df["Receipt_ID"]
        .astype(str)
        .str.strip()
    )

    df["OCR_Text"] = (
        df["OCR_Text"]
        .apply(safe_string)
    )

    if df["Receipt_ID"].duplicated().any():

        raise ValueError(
            "Duplicate Receipt_ID values found in test OCR."
        )

    print("Test OCR records:", len(df))

    return df[
        ["Receipt_ID", "OCR_Text"]
    ].copy()


# ============================================================
# 4. ANNOTATION VALUE EXTRACTION
# ============================================================

def extract_annotation_value(value):

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, (int, float)):
        return str(value)

    if isinstance(value, dict):

        for key in [
            "text",
            "value",
            "label",
            "content"
        ]:

            if key in value:

                result = extract_annotation_value(
                    value[key]
                )

                if result:
                    return result

        return ""

    if isinstance(value, list):

        parts = []

        for item in value:

            extracted = extract_annotation_value(item)

            if extracted:
                parts.append(extracted)

        return " ".join(parts).strip()

    return ""


def get_annotation_entity(entities, entity_name):

    if not isinstance(entities, dict):
        return ""

    target = entity_name.lower()

    for key, value in entities.items():

        if str(key).strip().lower() == target:

            return extract_annotation_value(value)

    return ""


# ============================================================
# 5. LOAD TEST ANNOTATIONS
# ============================================================

def load_annotations():

    print("\nLoading test annotations...")

    if not os.path.exists(ANNOTATION_FILE):

        raise FileNotFoundError(
            f"Annotation file not found:\n{ANNOTATION_FILE}"
        )

    records = []

    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

            receipt_id = safe_string(
                record.get("key", "")
            )

            entities = record.get(
                "entities",
                {}
            )

            company = get_annotation_entity(
                entities,
                "company"
            )

            address = get_annotation_entity(
                entities,
                "address"
            )

            date = get_annotation_entity(
                entities,
                "date"
            )

            records.append({

                "Receipt_ID": receipt_id,

                "Company_Ground_Truth": company,

                "Address_Ground_Truth": address,

                "Date_Ground_Truth_Raw": date
            })

    df = pd.DataFrame(records)

    if df.empty:

        raise ValueError(
            "No annotation records were loaded."
        )

    if df["Receipt_ID"].duplicated().any():

        raise ValueError(
            "Duplicate Receipt_ID values found in annotations."
        )

    print("Test annotation records:", len(df))

    return df


# ============================================================
# 6. NORMALIZE DATE GROUND TRUTH USING V3 DATE PARSER
# ============================================================

def normalize_date_ground_truth(value):

    value = safe_string(value)

    if not value:
        return ""

    # Try the exact V3 date parser first.
    parsed = v3.parse_date_candidate(value)

    if parsed:
        return safe_string(parsed)

    # If the annotation contains additional text,
    # find a date candidate and pass it to V3.
    date_pattern = re.compile(
        r"\b(?:"
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|"
        r"\d{4}[/-]\d{1,2}[/-]\d{1,2}"
        r"|"
        r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}"
        r"|"
        r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}"
        r")\b",
        re.IGNORECASE
    )

    match = date_pattern.search(value)

    if match:

        parsed = v3.parse_date_candidate(
            match.group(0)
        )

        if parsed:
            return safe_string(parsed)

    return ""


# ============================================================
# 7. PREPARE TEST DATA
# ============================================================

def prepare_test_data(ocr_df, annotation_df):

    print("\nMatching OCR and annotation records...")

    data = pd.merge(
        ocr_df,
        annotation_df,
        on="Receipt_ID",
        how="inner",
        validate="one_to_one"
    )

    print("Matched test records:", len(data))

    if len(data) != len(ocr_df):

        missing_ids = set(
            ocr_df["Receipt_ID"]
        ) - set(
            data["Receipt_ID"]
        )

        print(
            "WARNING: OCR records without annotations:",
            len(missing_ids)
        )

    if len(data) != len(annotation_df):

        missing_ids = set(
            annotation_df["Receipt_ID"]
        ) - set(
            data["Receipt_ID"]
        )

        print(
            "WARNING: Annotation records without OCR:",
            len(missing_ids)
        )

    data["Date_Ground_Truth"] = (
        data["Date_Ground_Truth_Raw"]
        .apply(normalize_date_ground_truth)
    )

    return data


# ============================================================
# 8. HANDLE V3 FUNCTION RETURN VALUES
# ============================================================

def unpack_v3_result(result):

    if isinstance(result, tuple):

        if len(result) >= 2:

            prediction = safe_string(result[0])
            source = safe_string(result[1])

            return prediction, source

        if len(result) == 1:

            return safe_string(result[0]), ""

    return safe_string(result), ""


# ============================================================
# 9. GENERATE TEST PREDICTIONS
# ============================================================

def generate_predictions(test_data):

    print("\nGenerating test predictions...")

    print("Company: V3")
    print("Address: V2")
    print("Date: V3")
    print("Total: excluded from this evaluation")

    results = []

    total_records = len(test_data)

    for index, row in test_data.iterrows():

        ocr_text = safe_string(
            row["OCR_Text"]
        )

        # ----------------------------------------------------
        # COMPANY - ORIGINAL V3 FUNCTION
        # ----------------------------------------------------

        company_result = v3.extract_company(
            ocr_text
        )

        company, company_source = unpack_v3_result(
            company_result
        )

        # ----------------------------------------------------
        # ADDRESS - ORIGINAL V2 FUNCTION
        #
        # Important:
        # V2 extract_address() returns ONE value only.
        # ----------------------------------------------------

        address = safe_string(
            v2.extract_address(ocr_text)
        )

        address_source = (
            "V2 extraction function "
            "(no source trace returned)"
        )

        # ----------------------------------------------------
        # DATE - ORIGINAL V3 FUNCTION
        # ----------------------------------------------------

        date_result = v3.extract_date(
            ocr_text
        )

        date, date_source = unpack_v3_result(
            date_result
        )

        results.append({

            "Receipt_ID": row["Receipt_ID"],

            "Company_Predicted": company,

            "Company_Source": company_source,

            "Address_Predicted": address,

            "Address_Source": address_source,

            "Date_Predicted": date,

            "Date_Source": date_source

        })

        if (index + 1) % 50 == 0:

            print(
                f"Processed {index + 1}/{total_records} receipts"
            )

    print(
        f"Processed {total_records}/{total_records} receipts"
    )

    return pd.DataFrame(results)


# ============================================================
# 10. CALCULATE ENTITY METRICS
# ============================================================

def calculate_entity_metrics(
    comparison,
    entity_name,
    ground_truth_column,
    prediction_column
):

    valid = comparison[
        comparison[ground_truth_column]
        .apply(lambda value: safe_string(value) != "")
    ].copy()

    exact_matches = 0

    fuzzy_scores = []

    non_empty_predictions = 0

    for _, row in valid.iterrows():

        ground_truth = safe_string(
            row[ground_truth_column]
        )

        prediction = safe_string(
            row[prediction_column]
        )

        if not prediction:
            continue

        non_empty_predictions += 1

        if entity_name in ["Company", "Address"]:

            if normalize_text(ground_truth) == normalize_text(prediction):

                exact_matches += 1

            fuzzy_scores.append(
                fuzzy_similarity(
                    ground_truth,
                    prediction
                )
            )

        elif entity_name == "Date":

            if ground_truth == prediction:

                exact_matches += 1

    valid_ground_truth = len(valid)

    precision = (
        exact_matches / non_empty_predictions
        if non_empty_predictions
        else 0
    )

    recall = (
        exact_matches / valid_ground_truth
        if valid_ground_truth
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    exact_match_rate = (
        exact_matches / valid_ground_truth * 100
        if valid_ground_truth
        else 0
    )

    mean_fuzzy = (
        sum(fuzzy_scores) / len(fuzzy_scores)
        if fuzzy_scores
        else None
    )

    return {

        "Entity": entity_name,

        "Valid_Ground_Truth": valid_ground_truth,

        "Non_Empty_Predictions": non_empty_predictions,

        "Exact_Matches": exact_matches,

        "Incorrect_or_Missing": (
            valid_ground_truth - exact_matches
        ),

        "Exact_Match_Rate_Percent": round(
            exact_match_rate,
            2
        ),

        "Precision": round(
            precision,
            4
        ),

        "Recall": round(
            recall,
            4
        ),

        "F1_Score": round(
            f1,
            4
        ),

        "Mean_Fuzzy_Similarity_Percent": (
            round(mean_fuzzy, 2)
            if mean_fuzzy is not None
            else None
        )
    }


# ============================================================
# 11. BUILD COMPARISON DATAFRAME
# ============================================================

def build_comparison(test_data, predictions):

    print("\nBuilding test comparison...")

    # OCR_Text is deliberately NOT included in predictions.
    # It remains in test_data and therefore cannot become
    # OCR_Text_x / OCR_Text_y during the merge.

    comparison = test_data.merge(
        predictions,
        on="Receipt_ID",
        how="left",
        validate="one_to_one"
    )

    comparison["Company_Correct"] = comparison.apply(

        lambda row:
        normalize_text(row["Company_Ground_Truth"])
        == normalize_text(row["Company_Predicted"])
        if safe_string(row["Company_Ground_Truth"])
        else False,

        axis=1
    )

    comparison["Address_Correct"] = comparison.apply(

        lambda row:
        normalize_text(row["Address_Ground_Truth"])
        == normalize_text(row["Address_Predicted"])
        if safe_string(row["Address_Ground_Truth"])
        else False,

        axis=1
    )

    comparison["Date_Correct"] = comparison.apply(

        lambda row:
        safe_string(row["Date_Ground_Truth"])
        == safe_string(row["Date_Predicted"])
        if safe_string(row["Date_Ground_Truth"])
        else False,

        axis=1
    )

    comparison["Company_Fuzzy_Similarity"] = comparison.apply(

        lambda row:
        fuzzy_similarity(
            row["Company_Ground_Truth"],
            row["Company_Predicted"]
        )
        if (
            safe_string(row["Company_Ground_Truth"])
            and safe_string(row["Company_Predicted"])
        )
        else 0.0,

        axis=1
    )

    comparison["Address_Fuzzy_Similarity"] = comparison.apply(

        lambda row:
        fuzzy_similarity(
            row["Address_Ground_Truth"],
            row["Address_Predicted"]
        )
        if (
            safe_string(row["Address_Ground_Truth"])
            and safe_string(row["Address_Predicted"])
        )
        else 0.0,

        axis=1
    )

    return comparison


# ============================================================
# 12. CREATE DETAILED ERROR RECORDS
# ============================================================

def extract_errors(comparison):

    print("\nExtracting incorrect predictions...")

    errors = []

    entity_columns = [

        (
            "Company",
            "Company_Ground_Truth",
            "Company_Predicted",
            "Company_Source"
        ),

        (
            "Address",
            "Address_Ground_Truth",
            "Address_Predicted",
            "Address_Source"
        ),

        (
            "Date",
            "Date_Ground_Truth",
            "Date_Predicted",
            "Date_Source"
        )

    ]

    for _, row in comparison.iterrows():

        for (
            entity,
            ground_truth_column,
            prediction_column,
            source_column
        ) in entity_columns:

            ground_truth = safe_string(
                row[ground_truth_column]
            )

            prediction = safe_string(
                row[prediction_column]
            )

            # Missing ground truth is excluded.
            if not ground_truth:
                continue

            if entity in ["Company", "Address"]:

                correct = (
                    normalize_text(ground_truth)
                    == normalize_text(prediction)
                )

            else:

                correct = (
                    ground_truth == prediction
                )

            if not correct:

                similarity = fuzzy_similarity(
                    ground_truth,
                    prediction
                ) if entity in ["Company", "Address"] else None

                errors.append({

                    "Receipt_ID": row["Receipt_ID"],

                    "Entity": entity,

                    "Ground_Truth": ground_truth,

                    "Prediction": prediction,

                    "Fuzzy_Similarity_Percent": similarity,

                    "OCR_Text": row["OCR_Text"],

                    "Source_Trace": safe_string(
                        row[source_column]
                    )

                })

    return pd.DataFrame(
        errors,
        columns=[
            "Receipt_ID",
            "Entity",
            "Ground_Truth",
            "Prediction",
            "Fuzzy_Similarity_Percent",
            "OCR_Text",
            "Source_Trace"
        ]
    )


# ============================================================
# 13. CALCULATE ALL METRICS
# ============================================================

def calculate_metrics(comparison):

    metrics = [

        calculate_entity_metrics(
            comparison,
            "Company",
            "Company_Ground_Truth",
            "Company_Predicted"
        ),

        calculate_entity_metrics(
            comparison,
            "Address",
            "Address_Ground_Truth",
            "Address_Predicted"
        ),

        calculate_entity_metrics(
            comparison,
            "Date",
            "Date_Ground_Truth",
            "Date_Predicted"
        )

    ]

    return pd.DataFrame(metrics)


# ============================================================
# 14. GENERATE SUMMARY REPORT
# ============================================================

def generate_report(
    comparison,
    metrics,
    errors
):

    report_path = os.path.join(
        OUTPUT_DIR,
        "company_address_date_test_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "COMPANY, ADDRESS AND DATE - TEST SET EVALUATION\n"
        )

        file.write(
            "V6 HYBRID EXTRACTION CONFIGURATION\n"
        )

        file.write("=" * 75 + "\n\n")

        file.write("EXTRACTION CONFIGURATION\n")
        file.write("-" * 75 + "\n")

        file.write("Company : V3\n")
        file.write("Address : V2\n")
        file.write("Date    : V3\n")
        file.write("Total   : Excluded; evaluated separately using V8.1\n\n")

        file.write("DATASET INFORMATION\n")
        file.write("-" * 75 + "\n")

        file.write(
            f"Matched test records: {len(comparison)}\n"
        )

        file.write(
            f"Total entity errors: {len(errors)}\n\n"
        )

        file.write("EVALUATION METRICS\n")
        file.write("-" * 75 + "\n")

        file.write(
            metrics.to_string(index=False)
        )

        file.write("\n\nERRORS BY ENTITY\n")
        file.write("-" * 75 + "\n")

        if errors.empty:

            file.write("No entity errors found.\n")

        else:

            file.write(
                errors["Entity"]
                .value_counts()
                .to_string()
            )

        file.write("\n\nMETHODOLOGY\n")
        file.write("-" * 75 + "\n")

        file.write(
            "Predictions were generated using OCR text only.\n"
        )

        file.write(
            "The existing test OCR output was reused.\n"
        )

        file.write(
            "Tesseract OCR was not rerun.\n"
        )

        file.write(
            "Company extraction used the original V3 function.\n"
        )

        file.write(
            "Address extraction used the original V2 function.\n"
        )

        file.write(
            "Date extraction used the original V3 function.\n"
        )

        file.write(
            "Ground-truth annotations were used only for evaluation.\n"
        )

        file.write(
            "Missing ground-truth values were excluded from field metrics.\n"
        )

        file.write(
            "Exact match is the primary evaluation metric.\n"
        )

        file.write(
            "Fuzzy similarity is supplementary for Company and Address.\n"
        )

        file.write(
            "Total extraction was excluded because it was evaluated separately.\n"
        )

    return report_path


# ============================================================
# 15. SAVE OUTPUT FILES
# ============================================================

def save_outputs(
    predictions,
    comparison,
    metrics,
    errors
):

    predictions_file = os.path.join(
        OUTPUT_DIR,
        "company_address_date_test_predictions.csv"
    )

    comparison_file = os.path.join(
        OUTPUT_DIR,
        "company_address_date_test_comparison.csv"
    )

    metrics_file = os.path.join(
        OUTPUT_DIR,
        "company_address_date_test_metrics.csv"
    )

    errors_file = os.path.join(
        OUTPUT_DIR,
        "company_address_date_test_errors.csv"
    )

    predictions.to_csv(
        predictions_file,
        index=False,
        encoding="utf-8-sig"
    )

    comparison.to_csv(
        comparison_file,
        index=False,
        encoding="utf-8-sig"
    )

    metrics.to_csv(
        metrics_file,
        index=False,
        encoding="utf-8-sig"
    )

    errors.to_csv(
        errors_file,
        index=False,
        encoding="utf-8-sig"
    )

    return [
        predictions_file,
        comparison_file,
        metrics_file,
        errors_file
    ]


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 75)

    print(
        "COMPANY, ADDRESS AND DATE - TEST SET EVALUATION"
    )

    print(
        "V6 HYBRID EXTRACTION CONFIGURATION"
    )

    print("=" * 75)

    # Step 1: Load OCR.
    ocr_df = load_ocr_results()

    # Step 2: Load annotations.
    annotation_df = load_annotations()

    # Step 3: Match data.
    test_data = prepare_test_data(
        ocr_df,
        annotation_df
    )

    # Step 4: Generate predictions.
    predictions = generate_predictions(
        test_data
    )

    # Step 5: Build comparison.
    comparison = build_comparison(
        test_data,
        predictions
    )

    # Step 6: Calculate metrics.
    print("\nCalculating evaluation metrics...")

    metrics = calculate_metrics(
        comparison
    )

    # Step 7: Extract errors.
    errors = extract_errors(
        comparison
    )

    # Step 8: Save files.
    print("\nSaving output files...")

    output_files = save_outputs(
        predictions,
        comparison,
        metrics,
        errors
    )

    # Step 9: Save report.
    report_path = generate_report(
        comparison,
        metrics,
        errors
    )

    # Step 10: Display final results.
    print("\n" + "=" * 75)

    print(
        "COMPANY, ADDRESS AND DATE TEST RESULTS"
    )

    print("=" * 75)

    print(
        metrics.to_string(index=False)
    )

    print("\nTotal test records:", len(comparison))

    print("Total entity errors:", len(errors))

    print("\nERRORS BY ENTITY")

    print("-" * 75)

    if errors.empty:

        print("No errors found.")

    else:

        print(
            errors["Entity"]
            .value_counts()
            .to_string()
        )

    print("\nPREDICTION COVERAGE")

    print("-" * 75)

    for entity, column in [

        ("Company", "Company_Predicted"),

        ("Address", "Address_Predicted"),

        ("Date", "Date_Predicted")

    ]:

        count = comparison[column].apply(
            lambda value: safe_string(value) != ""
        ).sum()

        print(
            f"{entity}: {count}/{len(comparison)}"
        )

    print("\nOUTPUT FILES")

    print("-" * 75)

    for path in output_files:

        print(path)

    print(report_path)

    print("\n" + "=" * 75)

    print(
        "COMPANY, ADDRESS AND DATE TEST EVALUATION COMPLETED"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
