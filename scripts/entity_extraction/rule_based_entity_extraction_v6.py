
import os
import re
import numpy as np
import pandas as pd

# ============================================================
# V6 - HYBRID RULE-BASED ENTITY EXTRACTION
# Company : V3
# Address : V2
# Date    : V3
# Total   : V3
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

V2_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V2",
    "training_entity_comparison_v2.csv"
)

V3_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V3",
    "training_entity_comparison_v3.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V6"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# 1. COLUMN DETECTION
# ------------------------------------------------------------

def simplify_column(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, entity, prediction=False):
    """
    Find an entity prediction or ground-truth column.
    Prints available columns if a required column is missing.
    """

    entity_key = simplify_column(entity)

    if prediction:
        candidates = []

        for col in df.columns:
            key = simplify_column(col)

            if entity_key in key and (
                "predicted" in key
                or "prediction" in key
                or key.endswith("pred")
            ):
                candidates.append(col)

        # Prefer the standard entity_Predicted column.
        preferred = [
            f"{entity}_Predicted",
            f"{entity}_Prediction",
            f"{entity}_Predicted_V2",
            f"{entity}_Predicted_V3"
        ]

        for name in preferred:
            for col in candidates:
                if simplify_column(col) == simplify_column(name):
                    return col

        if len(candidates) == 1:
            return candidates[0]

        # If several candidates exist, prefer the one with the
        # requested version marker, if present.
        version = "v2" if "v2" in os.path.basename(V2_FILE).lower() else None

        if version:
            version_matches = [
                col for col in candidates
                if version in simplify_column(col)
            ]
            if len(version_matches) == 1:
                return version_matches[0]

        if candidates:
            print(f"\nPossible prediction columns for {entity}:")
            for col in candidates:
                print(" -", col)

        raise KeyError(
            f"Could not uniquely identify the prediction column for {entity}."
        )

    # Ground-truth candidates. Prediction columns are excluded.
    candidates = []

    for col in df.columns:
        key = simplify_column(col)

        if entity_key not in key:
            continue

        if any(term in key for term in [
            "predicted", "prediction", "source", "trace"
        ]):
            continue

        if any(term in key for term in [
            "groundtruth", "normalized", "actual", "truth"
        ]) or key == entity_key:
            candidates.append(col)

    preferred = [
        f"{entity}_Normalized",
        f"{entity}_Ground_Truth",
        f"{entity}_GT",
        entity
    ]

    for name in preferred:
        for col in candidates:
            if simplify_column(col) == simplify_column(name):
                return col

    if len(candidates) == 1:
        return candidates[0]

    if candidates:
        print(f"\nPossible ground-truth columns for {entity}:")
        for col in candidates:
            print(" -", col)

    raise KeyError(
        f"Could not uniquely identify the ground-truth column for {entity}."
    )


def find_receipt_id(df):
    for col in df.columns:
        if simplify_column(col) in ["receiptid", "receipt"]:
            return col

    raise KeyError(
        "Receipt_ID column not found. Available columns: "
        + str(list(df.columns))
    )


# ------------------------------------------------------------
# 2. NORMALIZATION FOR EVALUATION
# ------------------------------------------------------------

def normalize_text(value):
    if pd.isna(value):
        return ""

    text = str(value).lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_total(value):
    if pd.isna(value):
        return None

    text = str(value).strip()

    if text == "":
        return None

    try:
        number = float(text.replace(",", ""))
        return round(number, 2)
    except (ValueError, TypeError):
        return None


# ------------------------------------------------------------
# 3. LOAD V2 AND V3 RESULTS
# ------------------------------------------------------------

print("=" * 75)
print("RULE-BASED ENTITY EXTRACTION - VERSION 6")
print("HYBRID MODEL")
print("=" * 75)

print("\nLoading V2 comparison data...")
v2 = pd.read_csv(V2_FILE)
print("V2 records:", len(v2))

print("\nLoading V3 comparison data...")
v3 = pd.read_csv(V3_FILE)
print("V3 records:", len(v3))


# Identify receipt ID columns.
v2_id = find_receipt_id(v2)
v3_id = find_receipt_id(v3)

# Identify the required prediction columns.
v2_address_col = find_column(v2, "Address", prediction=True)

v3_company_col = find_column(v3, "Company", prediction=True)
v3_date_col = find_column(v3, "Date", prediction=True)
v3_total_col = find_column(v3, "Total", prediction=True)

# Ground-truth columns are taken from V3 comparison data.
gt_company_col = find_column(v3, "Company", prediction=False)
gt_address_col = find_column(v3, "Address", prediction=False)
gt_date_col = find_column(v3, "Date", prediction=False)
gt_total_col = find_column(v3, "Total", prediction=False)

print("\nCOLUMN MAPPING")
print("-" * 75)
print("V2 Address prediction :", v2_address_col)
print("V3 Company prediction :", v3_company_col)
print("V3 Date prediction    :", v3_date_col)
print("V3 Total prediction   :", v3_total_col)
print("GT Company            :", gt_company_col)
print("GT Address            :", gt_address_col)
print("GT Date               :", gt_date_col)
print("GT Total              :", gt_total_col)


# ------------------------------------------------------------
# 4. PREPARE DATA AND MERGE BY RECEIPT ID
# ------------------------------------------------------------

v2_selected = v2[[v2_id, v2_address_col]].copy()
v2_selected.columns = ["Receipt_ID", "V2_Address_Predicted"]

v3_selected = v3[
    [
        v3_id,
        v3_company_col,
        v3_date_col,
        v3_total_col,
        gt_company_col,
        gt_address_col,
        gt_date_col,
        gt_total_col
    ]
].copy()

v3_selected = v3_selected.rename(columns={
    v3_id: "Receipt_ID",
    v3_company_col: "V3_Company_Predicted",
    v3_date_col: "V3_Date_Predicted",
    v3_total_col: "V3_Total_Predicted",
    gt_company_col: "Company_Ground_Truth",
    gt_address_col: "Address_Ground_Truth",
    gt_date_col: "Date_Ground_Truth",
    gt_total_col: "Total_Ground_Truth"
})

if v2_selected["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate Receipt_ID values found in V2 data.")

if v3_selected["Receipt_ID"].duplicated().any():
    raise ValueError("Duplicate Receipt_ID values found in V3 data.")

data = v3_selected.merge(
    v2_selected,
    on="Receipt_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nMERGE CHECK")
print("-" * 75)
print("V3 records:", len(v3_selected))
print("V2 records:", len(v2_selected))
print("Matched records:", (data["_merge"] == "both").sum())
print("V3 records without V2 match:", (data["_merge"] != "both").sum())

if (data["_merge"] != "both").any():
    missing_ids = data.loc[
        data["_merge"] != "both", "Receipt_ID"
    ].tolist()

    raise ValueError(
        "Some V3 receipts have no matching V2 record: "
        + str(missing_ids[:10])
    )

data.drop(columns=["_merge"], inplace=True)


# ------------------------------------------------------------
# 5. CREATE HYBRID PREDICTIONS
# ------------------------------------------------------------

data["Company_Predicted"] = data["V3_Company_Predicted"]
data["Address_Predicted"] = data["V2_Address_Predicted"]
data["Date_Predicted"] = data["V3_Date_Predicted"]
data["Total_Predicted"] = data["V3_Total_Predicted"]

data["Company_Source"] = "V3"
data["Address_Source"] = "V2"
data["Date_Source"] = "V3"
data["Total_Source"] = "V3"


# ------------------------------------------------------------
# 6. EVALUATION
# ------------------------------------------------------------

def evaluate_text_entity(df, entity):
    gt_col = f"{entity}_Ground_Truth"
    pred_col = f"{entity}_Predicted"

    valid = df[df[gt_col].notna()].copy()

    valid["GT_Normalized"] = valid[gt_col].apply(normalize_text)
    valid["Pred_Normalized"] = valid[pred_col].apply(normalize_text)

    valid["Correct"] = (
        (valid["GT_Normalized"] != "")
        & (valid["GT_Normalized"] == valid["Pred_Normalized"])
    )

    valid["Has_Prediction"] = valid["Pred_Normalized"] != ""

    total_gt = len(valid)
    predictions = int(valid["Has_Prediction"].sum())
    exact = int(valid["Correct"].sum())

    precision = exact / predictions if predictions else 0
    recall = exact / total_gt if total_gt else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "Entity": entity,
        "Valid_Ground_Truth": total_gt,
        "Predictions_Non_Empty": predictions,
        "Exact_Matches": exact,
        "Exact_Match_Rate_Percent": round(
            exact / total_gt * 100, 2
        ) if total_gt else 0,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4)
    }


def evaluate_total(df):
    gt_col = "Total_Ground_Truth"
    pred_col = "Total_Predicted"

    valid = df[df[gt_col].notna()].copy()

    valid["GT_Number"] = valid[gt_col].apply(normalize_total)
    valid["Pred_Number"] = valid[pred_col].apply(normalize_total)

    valid["Has_Prediction"] = valid["Pred_Number"].notna()

    valid["Correct"] = (
        valid["GT_Number"].notna()
        & valid["Pred_Number"].notna()
        & np.isclose(
            valid["GT_Number"].fillna(0),
            valid["Pred_Number"].fillna(0),
            atol=0.001
        )
    )

    total_gt = len(valid)
    predictions = int(valid["Has_Prediction"].sum())
    exact = int(valid["Correct"].sum())

    precision = exact / predictions if predictions else 0
    recall = exact / total_gt if total_gt else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "Entity": "Total",
        "Valid_Ground_Truth": total_gt,
        "Predictions_Non_Empty": predictions,
        "Exact_Matches": exact,
        "Exact_Match_Rate_Percent": round(
            exact / total_gt * 100, 2
        ) if total_gt else 0,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4)
    }


metrics = []

for entity in ["Company", "Address", "Date"]:
    metrics.append(evaluate_text_entity(data, entity))

metrics.append(evaluate_total(data))

metrics_df = pd.DataFrame(metrics)


# ------------------------------------------------------------
# 7. CREATE ERROR ANALYSIS FILE
# ------------------------------------------------------------

errors = []

for _, row in data.iterrows():

    for entity in ["Company", "Address", "Date"]:
        gt = row[f"{entity}_Ground_Truth"]
        pred = row[f"{entity}_Predicted"]

        if pd.isna(gt):
            continue

        gt_norm = normalize_text(gt)
        pred_norm = normalize_text(pred)

        if gt_norm != "" and gt_norm != pred_norm:
            errors.append({
                "Receipt_ID": row["Receipt_ID"],
                "Entity": entity,
                "Ground_Truth": gt,
                "Prediction": pred,
                "Source_Model": row[f"{entity}_Source"]
            })

    gt_total = normalize_total(row["Total_Ground_Truth"])
    pred_total = normalize_total(row["Total_Predicted"])

    if gt_total is not None:
        is_correct = (
            pred_total is not None
            and np.isclose(gt_total, pred_total, atol=0.001)
        )

        if not is_correct:
            errors.append({
                "Receipt_ID": row["Receipt_ID"],
                "Entity": "Total",
                "Ground_Truth": row["Total_Ground_Truth"],
                "Prediction": row["Total_Predicted"],
                "Source_Model": "V3"
            })

errors_df = pd.DataFrame(errors)


# ------------------------------------------------------------
# 8. SAVE OUTPUTS
# ------------------------------------------------------------

comparison_columns = [
    "Receipt_ID",
    "Company_Ground_Truth",
    "Company_Predicted",
    "Company_Source",
    "Address_Ground_Truth",
    "Address_Predicted",
    "Address_Source",
    "Date_Ground_Truth",
    "Date_Predicted",
    "Date_Source",
    "Total_Ground_Truth",
    "Total_Predicted",
    "Total_Source"
]

comparison_file = os.path.join(
    OUTPUT_DIR,
    "training_entity_comparison_v6.csv"
)

predictions_file = os.path.join(
    OUTPUT_DIR,
    "training_entity_predictions_v6.csv"
)

metrics_file = os.path.join(
    OUTPUT_DIR,
    "entity_evaluation_metrics_v6.csv"
)

errors_file = os.path.join(
    OUTPUT_DIR,
    "entity_extraction_errors_v6.csv"
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "v6_summary.txt"
)

data[comparison_columns].to_csv(
    comparison_file, index=False
)

data[[
    "Receipt_ID",
    "Company_Predicted",
    "Address_Predicted",
    "Date_Predicted",
    "Total_Predicted"
]].to_csv(predictions_file, index=False)

metrics_df.to_csv(metrics_file, index=False)
errors_df.to_csv(errors_file, index=False)


# ------------------------------------------------------------
# 9. PRINT RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("V6 EVALUATION RESULTS")
print("=" * 75)

print(metrics_df.to_string(index=False))

print("\nTotal entity errors:", len(errors_df))

print("\nERRORS BY ENTITY")
print("-" * 75)

if not errors_df.empty:
    print(errors_df["Entity"].value_counts().to_string())

print("\nOUTPUT FILES")
print("-" * 75)
print("Comparison :", comparison_file)
print("Predictions:", predictions_file)
print("Metrics    :", metrics_file)
print("Errors     :", errors_file)


# ------------------------------------------------------------
# 10. SAVE SUMMARY REPORT
# ------------------------------------------------------------

with open(summary_file, "w", encoding="utf-8") as file:
    file.write("RULE-BASED ENTITY EXTRACTION - VERSION 6\n")
    file.write("HYBRID ENTITY EXTRACTION\n")
    file.write("=" * 70 + "\n\n")

    file.write("Prediction sources:\n")
    file.write("Company : V3\n")
    file.write("Address : V2\n")
    file.write("Date    : V3\n")
    file.write("Total   : V3\n\n")

    file.write("Evaluation metrics:\n")
    file.write(metrics_df.to_string(index=False))
    file.write("\n\n")

    file.write(f"Total entity errors: {len(errors_df)}\n")

    if not errors_df.empty:
        file.write("\nErrors by entity:\n")
        file.write(errors_df["Entity"].value_counts().to_string())

    file.write("\n\nNote:\n")
    file.write(
        "Predictions were selected from existing V2 and V3 outputs. "
        "Ground-truth values were used only for evaluation, not for "
        "generating or selecting individual receipt predictions.\n"
    )

print("\nSummary saved:", summary_file)

print("\nV6 HYBRID EVALUATION COMPLETED!")
