
import os
import re
import pandas as pd

from datetime import datetime
from difflib import SequenceMatcher

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V1",
    "training_entity_comparison_v1.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V2"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def clean_line(line):
    return re.sub(r"\s+", " ", str(line)).strip()

def safe_string(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def normalize_text(value):
    value = safe_string(value).lower()
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()

def fuzzy_similarity(a, b):
    a = normalize_text(a)
    b = normalize_text(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio() * 100

# ============================================================
# 3. COMPANY EXTRACTION
# ============================================================

COMPANY_SUFFIXES = [
    "SDN BHD", "SDN. BHD.", "BHD", "BERHAD",
    "ENTERPRISE", "TRADING", "PTE LTD",
    "PRIVATE LIMITED", "LIMITED", "LTD"
]

COMPANY_EXCLUSIONS = [
    "TAX INVOICE", "CASH BILL", "RECEIPT",
    "INVOICE", "CUSTOMER", "DATE", "TIME",
    "TEL", "PHONE", "FAX", "GST", "SST",
    "REGISTRATION NO", "REG NO",
    "JALAN", "JLN", "TAMAN", "LOT ",
    "NO.", "NO ", "BLOCK", "KAWASAN",
    "PERINDUSTRIAN", "JOHOR BAHRU",
    "SELANGOR", "KUALA LUMPUR", "PENANG"
]

def extract_company(ocr_text):

    lines = [
        clean_line(line)
        for line in str(ocr_text).splitlines()
        if clean_line(line)
    ]

    candidates = []

    for index, line in enumerate(lines[:15]):

        upper = line.upper()

        if len(line) < 4 or len(line) > 90:
            continue

        if any(term in upper for term in COMPANY_EXCLUSIONS):
            continue

        letters = sum(c.isalpha() for c in line)
        digits = sum(c.isdigit() for c in line)

        if letters < 4 or digits > letters:
            continue

        words = line.split()

        if len(words) < 2 or len(words) > 12:
            continue

        score = max(0, 15 - index)

        uppercase_letters = sum(
            c.isupper() for c in line if c.isalpha()
        )

        uppercase_ratio = uppercase_letters / max(letters, 1)
        score += uppercase_ratio * 12

        if any(suffix in upper for suffix in COMPANY_SUFFIXES):
            score += 30

        business_terms = [
            "SDN", "BHD", "TRADING", "ENTERPRISE",
            "STORE", "MARKET", "MART", "RESTAURANT",
            "HOTEL", "PHARMACY", "SUPERMARKET",
            "GALLERY", "STATIONERY", "BOOKS"
        ]

        if any(term in upper for term in business_terms):
            score += 8

        address_terms = [
            "JALAN", "JLN", "TAMAN", "KAMPUNG",
            "KAWASAN", "LOT", "BLOCK", "LEVEL"
        ]

        if any(term in upper for term in address_terms):
            score -= 25

        score -= min(digits * 2, 15)

        candidates.append((score, line))

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[0], reverse=True)

    best_score, best_line = candidates[0]

    return best_line if best_score >= 8 else ""

# ============================================================
# 4. ADDRESS EXTRACTION
# ============================================================

ADDRESS_START_TERMS = [
    "JALAN", "JLN", "NO.", "NO ", "LOT ",
    "TAMAN", "KAMPUNG", "KG ", "BANDAR",
    "BLOCK", "BLOK", "LEVEL", "UNIT",
    "KAWASAN", "PERSIARAN", "LORONG",
    "BATU"
]

ADDRESS_CONTINUATION_TERMS = [
    "JALAN", "JLN", "TAMAN", "BANDAR",
    "KAMPUNG", "KG ", "JOHOR", "SELANGOR",
    "KUALA LUMPUR", "PENANG", "MELAKA",
    "PERAK", "PAHANG", "KEDAH", "SABAH",
    "SARAWAK", "TERENGGANU", "KELANTAN",
    "NEGERI SEMBILAN", "PERLIS",
    "MALAYSIA", "INDONESIA", "SINGAPORE",
    "KAWASAN", "PERINDUSTRIAN", "PERSIARAN",
    "LORONG", "POSTCODE"
]

ADDRESS_STOP_TERMS = [
    "TEL:", "TEL ", "PHONE", "FAX",
    "TAX INVOICE", "CASH BILL",
    "INVOICE NO", "INVOICE NUMBER",
    "DATE:", "TIME:", "CASHIER",
    "GST", "SST", "TAX SUMMARY",
    "ITEM", "DESCRIPTION", "QTY",
    "UNIT PRICE", "TOTAL", "SUBTOTAL",
    "CASH", "CHANGE", "THANK YOU",
    "CUSTOMER", "ROUNDING"
]

def looks_like_address_line(line):

    upper = line.upper()

    if any(term in upper for term in ADDRESS_CONTINUATION_TERMS):
        return True

    if re.search(r"\b\d{5}\b", line):
        return True

    if re.search(r"\b\d{1,5}[-/A-Z]*\b", upper):
        if any(term in upper for term in [
            "JALAN", "JLN", "LOT", "NO",
            "BLOCK", "UNIT"
        ]):
            return True

    return False

def extract_address(ocr_text):

    lines = [
        clean_line(line)
        for line in str(ocr_text).splitlines()
        if clean_line(line)
    ]

    candidates = []

    for index, line in enumerate(lines[:30]):

        upper = line.upper()

        matching_terms = [
            term for term in ADDRESS_START_TERMS
            if term in upper
        ]

        if not matching_terms:
            continue

        score = 10 + len(matching_terms) * 3

        if re.search(r"\b\d{5}\b", line):
            score += 8

        if any(term in upper for term in [
            "JALAN", "JLN", "LOT", "NO."
        ]):
            score += 8

        score -= index * 0.4

        if any(term in upper for term in [
            "TOTAL", "SUBTOTAL", "GST",
            "CASH", "CHANGE", "QTY", "PRICE"
        ]):
            score -= 20

        candidates.append((score, index))

    if not candidates:
        return ""

    candidates.sort(reverse=True)

    start_index = candidates[0][1]

    address_parts = []

    for index in range(
        start_index,
        min(start_index + 7, len(lines))
    ):

        line = lines[index]
        upper = line.upper()

        if index > start_index:

            if any(term in upper for term in ADDRESS_STOP_TERMS):
                break

            if not looks_like_address_line(line):
                break

        line = re.split(
            r"\b(?:TEL|PHONE|FAX)\s*[:.]?",
            line,
            flags=re.IGNORECASE
        )[0].strip()

        if line:
            address_parts.append(line)

        if re.search(r"\b\d{5}\b", line):
            break

    return clean_line(" ".join(address_parts))

# ============================================================
# 5. DATE EXTRACTION
# ============================================================

DATE_PATTERN = re.compile(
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

def parse_date_candidate(candidate):

    candidate = candidate.strip()
    candidate = re.sub(r",", "", candidate)

    formats = [
        "%d/%m/%Y", "%d-%m-%Y",
        "%d/%m/%y", "%d-%m-%y",
        "%Y-%m-%d", "%Y/%m/%d",
        "%d %b %Y", "%d %B %Y",
        "%d %b %y", "%d %B %y",
        "%b %d %Y", "%B %d %Y"
    ]

    for fmt in formats:

        try:
            parsed = datetime.strptime(candidate, fmt)

            if parsed.year < 2000 or parsed.year > 2035:
                continue

            return parsed.strftime("%Y-%m-%d")

        except ValueError:
            continue

    return None

def extract_date(ocr_text):

    lines = [
        clean_line(line)
        for line in str(ocr_text).splitlines()
        if clean_line(line)
    ]

    candidates = []

    for line_index, line in enumerate(lines):

        for match in DATE_PATTERN.finditer(line):

            raw_date = match.group(0)
            parsed_date = parse_date_candidate(raw_date)

            if not parsed_date:
                continue

            upper = line.upper()
            score = 0

            if "DATE" in upper:
                score += 30

            if "BILL DATE" in upper or "INVOICE DATE" in upper:
                score += 15

            if "TIME" in upper:
                score += 2

            score += max(0, 15 - line_index)

            if any(term in upper for term in [
                "EXPIRY", "EXPIRED",
                "VALID UNTIL", "BIRTH", "DELIVERY"
            ]):
                score -= 25

            candidates.append(
                (score, parsed_date)
            )

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[0], reverse=True)

    return candidates[0][1]

# ============================================================
# 6. TOTAL EXTRACTION
# ============================================================

AMOUNT_PATTERN = re.compile(
    r"(?<![\d/])"
    r"(?:RM|MYR|USD|SGD|[$])?\s*"
    r"-?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:[.,]\d{2})?"
    r"(?![\d/])",
    re.IGNORECASE
)

POSITIVE_TOTAL_TERMS = [
    ("TOTAL ROUNDED", 55),
    ("ROUNDED TOTAL", 55),
    ("GRAND TOTAL", 55),
    ("NETT TOTAL", 50),
    ("NET TOTAL", 48),
    ("TOTAL INCLUSIVE", 48),
    ("TOTAL INCL", 45),
    ("TOTAL AMOUNT", 42),
    ("TOTAL SALES", 40),
    ("AMOUNT DUE", 45),
    ("NETT", 30),
    ("TOTAL", 25)
]

NEGATIVE_TOTAL_TERMS = [
    "SUBTOTAL", "SUB-TOTAL", "SUB TOTAL",
    "TOTAL QTY", "TOTAL QUANTITY",
    "TOTAL ITEMS", "TOTAL ITEM",
    "CASH", "CHANGE", "ROUNDING",
    "DISCOUNT", "SERVICE CHARGE",
    "GST", "SST", "TAX", "EXCL",
    "EXCLUSIVE", "UNIT PRICE", "PRICE",
    "BALANCE", "TENDER", "PAID"
]

def parse_amount(raw_amount):

    value = raw_amount.upper()

    value = re.sub(r"RM|MYR|USD|SGD|\$", "", value)
    value = value.replace(" ", "")
    value = value.replace("−", "-")

    if not value:
        return None

    if "," in value and "." in value:

        if value.rfind(".") > value.rfind(","):
            value = value.replace(",", "")
        else:
            value = value.replace(".", "")
            value = value.replace(",", ".")

    elif "," in value:

        parts = value.split(",")

        if len(parts) == 2 and len(parts[1]) == 2:
            value = value.replace(",", ".")

        elif len(parts) > 2:
            value = value.replace(",", "")

        else:
            value = value.replace(",", "")

    elif value.count(".") > 1:

        parts = value.split(".")
        value = "".join(parts[:-1]) + "." + parts[-1]

    try:

        amount = float(value)

        if amount < 0:
            return None

        return round(amount, 2)

    except ValueError:
        return None

def extract_total(ocr_text):

    lines = [
        clean_line(line)
        for line in str(ocr_text).splitlines()
        if clean_line(line)
    ]

    candidates = []

    for line_index, line in enumerate(lines):

        upper = line.upper()
        matches = list(AMOUNT_PATTERN.finditer(line))

        if not matches:
            continue

        positive_score = 0

        for term, points in POSITIVE_TOTAL_TERMS:

            if term in upper:
                positive_score = max(positive_score, points)

        if positive_score == 0:
            continue

        negative_penalty = 0

        for term in NEGATIVE_TOTAL_TERMS:

            if term in upper:

                if term in ["TAX", "GST"] and (
                    "TOTAL INCL" in upper
                    or "TOTAL INCLUSIVE" in upper
                ):
                    continue

                negative_penalty += 35

        line_score = positive_score - negative_penalty

        line_score += min(line_index * 0.15, 8)

        for match in matches:

            raw_amount = match.group(0)
            amount = parse_amount(raw_amount)

            if amount is None:
                continue

            amount_score = line_score

            if amount == 0:
                amount_score -= 25

            candidates.append(
                (
                    amount_score,
                    line_index,
                    amount,
                    line
                )
            )

    if not candidates:
        return "", ""

    candidates.sort(
        key=lambda x: (x[0], x[1]),
        reverse=True
    )

    best = candidates[0]

    return best[2], best[3]

# ============================================================
# 7. EVALUATION
# ============================================================

def evaluate_entity(
    df,
    entity_name,
    gt_column,
    pred_column
):

    valid = df[
        df[gt_column].apply(
            lambda x: safe_string(x) != ""
        )
    ].copy()

    valid_gt = len(valid)

    non_empty_predictions = valid[
        valid[pred_column].apply(
            lambda x: safe_string(x) != ""
        )
    ]

    prediction_count = len(non_empty_predictions)

    exact_matches = 0
    fuzzy_scores = []

    for _, row in valid.iterrows():

        gt = safe_string(row[gt_column])
        pred = safe_string(row[pred_column])

        if not pred:
            continue

        if entity_name in ["Company", "Address"]:

            if normalize_text(gt) == normalize_text(pred):
                exact_matches += 1

            fuzzy_scores.append(
                fuzzy_similarity(gt, pred)
            )

        elif entity_name == "Date":

            if gt == pred:
                exact_matches += 1

        elif entity_name == "Total":

            try:
                if round(float(gt), 2) == round(float(pred), 2):
                    exact_matches += 1

            except (ValueError, TypeError):
                pass

    precision = (
        exact_matches / prediction_count
        if prediction_count else 0
    )

    recall = (
        exact_matches / valid_gt
        if valid_gt else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    exact_match_rate = (
        exact_matches / valid_gt
        if valid_gt else 0
    )

    return {
        "Entity": entity_name,
        "Valid_Ground_Truth": valid_gt,
        "Non_Empty_Predictions": prediction_count,
        "Exact_Matches": exact_matches,
        "Exact_Match_Rate_Percent": round(
            exact_match_rate * 100, 2
        ),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "Mean_Fuzzy_Similarity_Percent": (
            round(sum(fuzzy_scores) / len(fuzzy_scores), 2)
            if fuzzy_scores else None
        )
    }

# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("RULE-BASED ENTITY EXTRACTION - VERSION 2")
    print("=" * 75)

    if not os.path.exists(INPUT_FILE):

        print("\nERROR: Input file not found:")
        print(INPUT_FILE)
        return

    print("\nLoading V1 training comparison data...")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Receipt_ID",
        "OCR_Text",
        "Company",
        "Address",
        "Date_Normalized",
        "Total_Normalized"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        print("\nERROR: Missing required columns:")
        print(missing_columns)
        return

    print("Records loaded:", len(df))

    # --------------------------------------------------------
    # Generate predictions using OCR text only.
    # --------------------------------------------------------

    print("\nExtracting entities from OCR text...")

    predictions = []

    for index, row in df.iterrows():

        ocr_text = safe_string(row["OCR_Text"])

        predicted_company = extract_company(ocr_text)
        predicted_address = extract_address(ocr_text)
        predicted_date = extract_date(ocr_text)

        predicted_total, total_source_line = extract_total(
            ocr_text
        )

        predictions.append({

            "Receipt_ID": row["Receipt_ID"],

            "Predicted_Company": predicted_company,

            "Predicted_Address": predicted_address,

            "Predicted_Date": predicted_date,

            "Predicted_Total": predicted_total,

            "Total_Source_Line": total_source_line
        })

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(df)} receipts"
            )

    pred_df = pd.DataFrame(predictions)

    # --------------------------------------------------------
    # FIX: Remove old V1 prediction columns before merging.
    # This prevents Pandas from creating _x and _y suffixes.
    # --------------------------------------------------------

    v1_prediction_columns = [
        "Predicted_Company",
        "Predicted_Address",
        "Predicted_Date",
        "Predicted_Total",
        "Total_Source_Line"
    ]

    df_for_comparison = df.drop(
        columns=v1_prediction_columns,
        errors="ignore"
    ).copy()

    comparison = df_for_comparison.merge(
        pred_df,
        on="Receipt_ID",
        how="left",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # Evaluation metrics
    # --------------------------------------------------------

    print("\nEvaluating extracted entities...")

    metrics = []

    metrics.append(
        evaluate_entity(
            comparison,
            "Company",
            "Company",
            "Predicted_Company"
        )
    )

    metrics.append(
        evaluate_entity(
            comparison,
            "Address",
            "Address",
            "Predicted_Address"
        )
    )

    metrics.append(
        evaluate_entity(
            comparison,
            "Date",
            "Date_Normalized",
            "Predicted_Date"
        )
    )

    metrics.append(
        evaluate_entity(
            comparison,
            "Total",
            "Total_Normalized",
            "Predicted_Total"
        )
    )

    metrics_df = pd.DataFrame(metrics)

    # --------------------------------------------------------
    # Error analysis
    # --------------------------------------------------------

    error_records = []

    entity_columns = [
        ("Company", "Company", "Predicted_Company"),
        ("Address", "Address", "Predicted_Address"),
        ("Date", "Date_Normalized", "Predicted_Date"),
        ("Total", "Total_Normalized", "Predicted_Total")
    ]

    for _, row in comparison.iterrows():

        for entity, gt_col, pred_col in entity_columns:

            gt = safe_string(row[gt_col])
            pred = safe_string(row[pred_col])

            # Missing ground truth is excluded.
            if not gt:
                continue

            if entity in ["Company", "Address"]:

                is_correct = (
                    normalize_text(gt) == normalize_text(pred)
                )

            elif entity == "Total":

                try:

                    is_correct = (
                        pred != ""
                        and round(float(gt), 2)
                        == round(float(pred), 2)
                    )

                except (ValueError, TypeError):

                    is_correct = False

            else:

                is_correct = gt == pred

            if not is_correct:

                error_records.append({

                    "Receipt_ID": row["Receipt_ID"],

                    "Entity": entity,

                    "Ground_Truth": gt,

                    "Prediction": pred,

                    "OCR_Text": row["OCR_Text"]
                })

    errors_df = pd.DataFrame(
        error_records,
        columns=[
            "Receipt_ID",
            "Entity",
            "Ground_Truth",
            "Prediction",
            "OCR_Text"
        ]
    )

    # --------------------------------------------------------
    # Save output files
    # --------------------------------------------------------

    predictions_path = os.path.join(
        OUTPUT_DIR,
        "training_entity_predictions_v2.csv"
    )

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "entity_evaluation_metrics_v2.csv"
    )

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "training_entity_comparison_v2.csv"
    )

    errors_path = os.path.join(
        OUTPUT_DIR,
        "entity_extraction_errors_v2.csv"
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "v2_summary.txt"
    )

    pred_df.to_csv(
        predictions_path,
        index=False
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    errors_df.to_csv(
        errors_path,
        index=False
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V2 ENTITY EXTRACTION RESULTS")
    print("=" * 75)

    print(
        metrics_df.to_string(index=False)
    )

    print("\nTotal entity errors:", len(errors_df))

    print("\nPrediction coverage:")

    for entity, column in [
        ("Company", "Predicted_Company"),
        ("Address", "Predicted_Address"),
        ("Date", "Predicted_Date"),
        ("Total", "Predicted_Total")
    ]:

        count = comparison[column].apply(
            lambda x: safe_string(x) != ""
        ).sum()

        print(
            f"{entity}: {count}/{len(comparison)}"
        )

    # --------------------------------------------------------
    # Summary report
    # --------------------------------------------------------

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "RULE-BASED ENTITY EXTRACTION V2 SUMMARY\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write(
            f"Training records: {len(comparison)}\n"
        )

        file.write(
            f"Total entity errors: {len(errors_df)}\n\n"
        )

        file.write(
            metrics_df.to_string(index=False)
        )

        file.write("\n\n")

        file.write(
            "METHODOLOGY NOTES\n"
            "-----------------\n"
            "Predictions were generated using OCR text only.\n"
            "Ground-truth annotations were used only for evaluation.\n"
            "The test split was not used in this experiment.\n"
            "Exact match is the primary evaluation metric.\n"
            "Fuzzy similarity is supplementary for Company and Address.\n"
        )

    print("\n" + "=" * 75)
    print("FILES SAVED SUCCESSFULLY")
    print("=" * 75)

    print(predictions_path)
    print(metrics_path)
    print(comparison_path)
    print(errors_path)
    print(summary_path)

    print("\nV2 processing completed successfully.")

if __name__ == "__main__":
    main()