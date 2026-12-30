
import os
import re
import pandas as pd
from datetime import datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher

# ============================================================
# RULE-BASED INTELLIGENT DOCUMENT UNDERSTANDING - V3
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V2",
    "training_entity_comparison_v2.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V3"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def clean_line(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def safe_string(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_text(value):
    value = safe_string(value).lower()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def fuzzy_similarity(a, b):
    a = normalize_text(a)
    b = normalize_text(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio() * 100


def get_lines(ocr_text):
    return [
        clean_line(line)
        for line in str(ocr_text).splitlines()
        if clean_line(line)
    ]


# ============================================================
# 2. COMPANY EXTRACTION
# ============================================================

COMPANY_SUFFIXES = (
    "SDN BHD", "SDN. BHD.", "BHD", "BERHAD",
    "ENTERPRISE", "TRADING", "PTE LTD",
    "PRIVATE LIMITED", "LIMITED", "LTD"
)

COMPANY_BUSINESS_TERMS = (
    "RESTAURANT", "RESTORAN", "MART", "MARKET",
    "STORE", "SUPERMARKET", "PHARMACY", "HOTEL",
    "CAFE", "GALLERY", "STATIONERY", "BOOKS",
    "MOTOR", "HARDWARE", "TRADING", "ENTERPRISE",
    "SDN", "BHD"
)

COMPANY_EXCLUSIONS = (
    "TAX INVOICE", "CASH BILL", "RECEIPT",
    "INVOICE", "CUSTOMER", "DATE", "TIME",
    "TEL", "PHONE", "FAX", "GST", "SST",
    "REGISTRATION NO", "REG NO", "JALAN",
    "JLN", "TAMAN", "KAWASAN",
    "PERINDUSTRIAN", "JOHOR BAHRU",
    "SELANGOR", "KUALA LUMPUR", "PENANG",
    "THANK YOU", "CASHIER", "TABLE NO"
)


def extract_company(ocr_text):

    lines = get_lines(ocr_text)
    candidates = []

    for index, line in enumerate(lines[:20]):

        upper = line.upper()

        if len(line) < 4 or len(line) > 100:
            continue

        if any(term in upper for term in COMPANY_EXCLUSIONS):
            continue

        letters = sum(ch.isalpha() for ch in line)
        digits = sum(ch.isdigit() for ch in line)
        words = line.split()

        if letters < 4 or digits > letters:
            continue

        if not (2 <= len(words) <= 14):
            continue

        score = max(0, 22 - index * 1.25)

        if any(term in upper for term in COMPANY_SUFFIXES):
            score += 28

        if any(term in upper for term in COMPANY_BUSINESS_TERMS):
            score += 12

        uppercase_letters = sum(
            ch.isupper() for ch in line if ch.isalpha()
        )

        uppercase_ratio = uppercase_letters / max(letters, 1)
        score += uppercase_ratio * 8

        if re.search(r"\b\d{5}\b", line):
            score -= 18

        if re.search(
            r"\b(?:TEL|FAX|PHONE|REG(?:ISTRATION)?\s*NO)\b",
            upper
        ):
            score -= 25

        if re.search(
            r"\b(?:JALAN|JLN|TAMAN|LOT|BLOCK|LEVEL|UNIT)\b",
            upper
        ):
            score -= 22

        score -= min(digits * 1.5, 15)

        if len(words) > 9:
            score -= (len(words) - 9) * 2

        candidates.append((score, index, line))

    if not candidates:
        return "", ""

    candidates.sort(
        key=lambda item: (item[0], -item[1]),
        reverse=True
    )

    best_score, best_index, best_line = candidates[0]

    if best_score < 8:
        return "", ""

    source = f"line {best_index + 1}: {best_line}"

    return best_line, source


# ============================================================
# 3. ADDRESS EXTRACTION
# ============================================================

ADDRESS_START_RE = re.compile(
    r"\b(JALAN|JLN|NO\.?|LOT|TAMAN|KAMPUNG|KG|"
    r"BANDAR|BLOCK|BLOK|LEVEL|UNIT|KAWASAN|"
    r"PERSIARAN|LORONG|BATU)\b",
    re.IGNORECASE
)

ADDRESS_GEO_TERMS = (
    "JOHOR", "SELANGOR", "KUALA LUMPUR",
    "PENANG", "MELAKA", "PERAK", "PAHANG",
    "KEDAH", "SABAH", "SARAWAK", "TERENGGANU",
    "KELANTAN", "NEGERI SEMBILAN", "PERLIS",
    "MALAYSIA", "INDONESIA", "SINGAPORE"
)

ADDRESS_STOP_RE = re.compile(
    r"\b(TAX INVOICE|CASH BILL|INVOICE NO|"
    r"INVOICE NUMBER|DATE\s*:|TIME\s*:|CASHIER|"
    r"TAX SUMMARY|ITEM|DESCRIPTION|QTY|UNIT PRICE|"
    r"SUBTOTAL|GRAND TOTAL|TOTAL\s*:|CASH\s*:|"
    r"CHANGE|THANK YOU|CUSTOMER|ROUNDING)\b",
    re.IGNORECASE
)


def is_address_continuation(line):

    upper = line.upper()

    if ADDRESS_STOP_RE.search(line):
        return False

    if ADDRESS_START_RE.search(line):
        return True

    if any(term in upper for term in ADDRESS_GEO_TERMS):
        return True

    if re.search(r"\b\d{5}\b", line):
        return True

    if re.search(r"\d", line) and (
        "," in line or "/" in line or "-" in line
    ):
        return True

    return False


def extract_address(ocr_text):

    lines = get_lines(ocr_text)
    candidates = []

    for index, line in enumerate(lines[:35]):

        upper = line.upper()

        if not ADDRESS_START_RE.search(line):
            continue

        score = 10 - index * 0.25

        if re.search(r"\b\d{5}\b", line):
            score += 5

        if re.search(
            r"\b(?:JALAN|JLN|LOT|NO\.?)\b",
            upper
        ):
            score += 7

        if ADDRESS_STOP_RE.search(line):
            score -= 25

        candidates.append((score, index))

    if not candidates:
        return "", ""

    candidates.sort(reverse=True)

    start_index = candidates[0][1]

    address_parts = []
    source_indices = []
    postcode_seen = False

    for index in range(
        start_index,
        min(start_index + 8, len(lines))
    ):

        line = lines[index]

        if index > start_index:

            upper = line.upper()

            is_geo = any(
                term in upper
                for term in ADDRESS_GEO_TERMS
            )

            if ADDRESS_STOP_RE.search(line):
                break

            if postcode_seen and not is_geo:
                break

            if not is_address_continuation(line):
                break

        line = re.split(
            r"\b(?:TEL|PHONE|FAX)\s*[:.]?",
            line,
            maxsplit=1,
            flags=re.IGNORECASE
        )[0].strip()

        if not line:
            break

        address_parts.append(line)
        source_indices.append(index + 1)

        if re.search(r"\b\d{5}\b", line):
            postcode_seen = True

    result = clean_line(" ".join(address_parts))

    if source_indices:
        source = (
            f"lines {source_indices[0]}-"
            f"{source_indices[-1]}: {result}"
        )
    else:
        source = ""

    return result, source


# ============================================================
# 4. DATE EXTRACTION
# ============================================================

# CORRECTED DATE PATTERN
# Prevents matching a date expression starting inside a word.
DATE_PATTERN = re.compile(
    r"(?<!\d)(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{2,4}"
    r")(?!\d)",
    re.IGNORECASE
)

DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%d %b %y",
    "%d %B %y",
    "%b %d %Y",
    "%B %d %Y",
    "%m/%d/%Y"
)


def parse_date_candidate(candidate):

    candidate = re.sub(",", "", candidate.strip())

    for fmt in DATE_FORMATS:

        try:
            parsed = datetime.strptime(candidate, fmt)

            if 2000 <= parsed.year <= 2035:
                return parsed.strftime("%Y-%m-%d")

        except ValueError:
            continue

    return ""


def extract_date(ocr_text):

    lines = get_lines(ocr_text)
    candidates = []

    for line_index, line in enumerate(lines):

        upper = line.upper()

        for match in DATE_PATTERN.finditer(line):

            raw_date = match.group(0)
            parsed_date = parse_date_candidate(raw_date)

            if not parsed_date:
                continue

            score = max(0, 15 - line_index * 0.5)

            if "DATE" in upper:
                score += 28

            if (
                "BILL DATE" in upper
                or "INVOICE DATE" in upper
            ):
                score += 12

            if "RECEIPT DATE" in upper:
                score += 12

            if "TIME" in upper:
                score += 2

            if any(term in upper for term in (
                "EXPIRY", "EXPIRED", "VALID UNTIL",
                "BIRTH", "DELIVERY", "DUE DATE"
            )):
                score -= 35

            candidates.append(
                (score, line_index, parsed_date, line)
            )

    if not candidates:
        return "", ""

    candidates.sort(
        key=lambda item: (item[0], -item[1]),
        reverse=True
    )

    best = candidates[0]

    return (
        best[2],
        f"line {best[1] + 1}: {best[3]}"
    )


# ============================================================
# 5. TOTAL EXTRACTION
# ============================================================

AMOUNT_PATTERN = re.compile(
    r"(?<![\d/])"
    r"(?:RM|MYR|USD|SGD|[$])?\s*"
    r"-?(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:[.,]\d{2})?"
    r"(?![\d/])",
    re.IGNORECASE
)

TOTAL_LABEL_SCORES = (
    ("GRAND TOTAL", 75),
    ("TOTAL PAYABLE", 78),
    ("TOTAL ROUNDED", 62),
    ("ROUNDED TOTAL", 62),
    ("NETT TOTAL", 65),
    ("NET TOTAL", 62),
    ("AMOUNT DUE", 68),
    ("TOTAL INCLUSIVE", 64),
    ("TOTAL INCL", 60),
    ("TOTAL AMOUNT", 55),
    ("TOTAL SALES", 52),
    ("NETT", 35),
    ("TOTAL", 30)
)

TOTAL_NEGATIVE_TERMS = (
    "SUBTOTAL", "SUB-TOTAL", "SUB TOTAL",
    "TOTAL QTY", "TOTAL QUANTITY",
    "TOTAL ITEMS", "TOTAL ITEM",
    "CHANGE", "ROUNDING", "DISCOUNT",
    "SERVICE CHARGE", "UNIT PRICE",
    "BALANCE", "TENDER", "CASH RECEIVED",
    "AMOUNT COLLECTED", "TOTAL AMOUNT COLLECTED",
    "TAX SUMMARY", "GST AMOUNT", "SST AMOUNT",
    "TAX", "GST", "SST", "EXCLUSIVE", "EXCL"
)


def parse_amount(raw):

    value = raw.upper().strip()

    value = re.sub(
        r"RM|MYR|USD|SGD|\$",
        "",
        value
    )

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

        chunks = value.split(",")

        if len(chunks) == 2 and len(chunks[1]) == 2:
            value = value.replace(",", ".")
        else:
            value = value.replace(",", "")

    elif value.count(".") > 1:

        chunks = value.split(".")
        value = "".join(chunks[:-1]) + "." + chunks[-1]

    try:

        amount = Decimal(value)

        if amount < 0:
            return None

        return amount.quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError):
        return None


def extract_total(ocr_text):

    lines = get_lines(ocr_text)
    candidates = []

    for line_index, line in enumerate(lines):

        upper = line.upper()
        matches = list(AMOUNT_PATTERN.finditer(line))

        if not matches:
            continue

        label_score = 0
        matched_label = ""

        for label, points in TOTAL_LABEL_SCORES:

            if label in upper and points > label_score:
                label_score = points
                matched_label = label

        if label_score == 0:
            continue

        negative_penalty = 0

        for term in TOTAL_NEGATIVE_TERMS:

            if term in upper:
                negative_penalty += 38

        if (
            "TOTAL INCL" in upper
            or "TOTAL INCLUSIVE" in upper
        ):
            if "GST" in upper or "TAX" in upper:
                negative_penalty = max(
                    0,
                    negative_penalty - 38
                )

        for match in matches:

            raw = match.group(0)
            amount = parse_amount(raw)

            if amount is None:
                continue

            score = label_score - negative_penalty

            if re.search(r"[.,]\d{2}$", raw.strip()):
                score += 9
            else:
                score -= 5

            digits = re.sub(r"\D", "", raw)

            if (
                len(digits) >= 6
                and not re.search(r"[.,]\d{2}$", raw.strip())
            ):
                score -= 18

            if amount == Decimal("0.00"):
                score -= 30

            label_position = upper.find(matched_label)

            if (
                label_position >= 0
                and match.start() >= label_position
            ):
                score += 8

            score += min(line_index * 0.12, 6)

            candidates.append({
                "score": score,
                "line_index": line_index,
                "amount": amount,
                "line": line,
                "raw": raw
            })

    if not candidates:
        return "", "", ""

    candidates.sort(
        key=lambda item: (
            item["score"],
            item["line_index"]
        ),
        reverse=True
    )

    best = candidates[0]

    trace = (
        f'line {best["line_index"] + 1}; '
        f'raw="{best["raw"]}"; '
        f'score={best["score"]}'
    )

    return (
        float(best["amount"]),
        best["line"],
        trace
    )


# ============================================================
# 6. EVALUATION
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

    prediction_rows = valid[
        valid[pred_column].apply(
            lambda x: safe_string(x) != ""
        )
    ]

    exact_matches = 0
    fuzzy_scores = []

    for _, row in valid.iterrows():

        gt = safe_string(row[gt_column])
        pred = safe_string(row[pred_column])

        if not pred:
            continue

        if entity_name in ("Company", "Address"):

            correct = normalize_text(gt) == normalize_text(pred)

            fuzzy_scores.append(
                fuzzy_similarity(gt, pred)
            )

        elif entity_name == "Date":

            correct = gt == pred

        else:

            try:
                correct = (
                    round(float(gt), 2)
                    == round(float(pred), 2)
                )
            except (ValueError, TypeError):
                correct = False

        if correct:
            exact_matches += 1

    valid_gt = len(valid)
    prediction_count = len(prediction_rows)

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

    return {
        "Entity": entity_name,
        "Valid_Ground_Truth": valid_gt,
        "Non_Empty_Predictions": prediction_count,
        "Exact_Matches": exact_matches,
        "Exact_Match_Rate_Percent": round(
            100 * exact_matches / valid_gt, 2
        ) if valid_gt else 0,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "Mean_Fuzzy_Similarity_Percent": (
            round(
                sum(fuzzy_scores) / len(fuzzy_scores),
                2
            )
            if fuzzy_scores else None
        )
    }


def is_correct_prediction(entity, gt, pred):

    if entity in ("Company", "Address"):
        return normalize_text(gt) == normalize_text(pred)

    if entity == "Date":
        return gt == pred

    try:
        return (
            pred != ""
            and round(float(gt), 2)
            == round(float(pred), 2)
        )
    except (ValueError, TypeError):
        return False


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("RULE-BASED ENTITY EXTRACTION - VERSION 3")
    print("=" * 75)

    if not os.path.exists(INPUT_FILE):

        print("\nERROR: V2 input file not found:")
        print(INPUT_FILE)

        print("\nMake sure V2 has completed successfully.")
        return

    print("\nLoading V2 training comparison data...")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Receipt_ID",
        "OCR_Text",
        "Company",
        "Address",
        "Date_Normalized",
        "Total_Normalized"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        print("\nERROR: Missing required columns:", missing)
        return

    if df["Receipt_ID"].duplicated().any():

        print("\nERROR: Duplicate Receipt_ID values found.")
        return

    print("Training records loaded:", len(df))

    print("\nGenerating predictions from OCR text only...")

    predictions = []

    for index, row in df.iterrows():

        ocr_text = safe_string(row["OCR_Text"])

        company, company_source = extract_company(ocr_text)
        address, address_source = extract_address(ocr_text)
        date, date_source = extract_date(ocr_text)

        total, total_source_line, total_trace = extract_total(
            ocr_text
        )

        predictions.append({

            "Receipt_ID": row["Receipt_ID"],

            "Predicted_Company": company,
            "Company_Source": company_source,

            "Predicted_Address": address,
            "Address_Source": address_source,

            "Predicted_Date": date,
            "Date_Source": date_source,

            "Predicted_Total": total,
            "Total_Source_Line": total_source_line,
            "Total_Candidate_Trace": total_trace
        })

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/{len(df)} receipts"
            )

    pred_df = pd.DataFrame(predictions)

    old_prediction_columns = [
        col for col in df.columns
        if (
            col.startswith("Predicted_")
            or col.endswith("_Source")
            or col in (
                "Total_Source_Line",
                "Total_Candidate_Trace"
            )
        )
    ]

    comparison_base = df.drop(
        columns=old_prediction_columns,
        errors="ignore"
    ).copy()

    comparison = comparison_base.merge(
        pred_df,
        on="Receipt_ID",
        how="left",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    print("\nEvaluating predictions...")

    metrics = pd.DataFrame([

        evaluate_entity(
            comparison,
            "Company",
            "Company",
            "Predicted_Company"
        ),

        evaluate_entity(
            comparison,
            "Address",
            "Address",
            "Predicted_Address"
        ),

        evaluate_entity(
            comparison,
            "Date",
            "Date_Normalized",
            "Predicted_Date"
        ),

        evaluate_entity(
            comparison,
            "Total",
            "Total_Normalized",
            "Predicted_Total"
        )

    ])

    # --------------------------------------------------------
    # Error analysis
    # --------------------------------------------------------

    entity_columns = [

        ("Company", "Company", "Predicted_Company"),

        ("Address", "Address", "Predicted_Address"),

        ("Date", "Date_Normalized", "Predicted_Date"),

        ("Total", "Total_Normalized", "Predicted_Total")

    ]

    errors = []

    for _, row in comparison.iterrows():

        for entity, gt_col, pred_col in entity_columns:

            gt = safe_string(row[gt_col])
            pred = safe_string(row[pred_col])

            if not gt:
                continue

            if not is_correct_prediction(entity, gt, pred):

                if entity == "Company":
                    trace = row["Company_Source"]

                elif entity == "Address":
                    trace = row["Address_Source"]

                elif entity == "Date":
                    trace = row["Date_Source"]

                else:
                    trace = row["Total_Candidate_Trace"]

                errors.append({

                    "Receipt_ID": row["Receipt_ID"],

                    "Entity": entity,

                    "Ground_Truth": gt,

                    "Prediction": pred,

                    "OCR_Text": row["OCR_Text"],

                    "Source_Trace": trace

                })

    errors_df = pd.DataFrame(
        errors,
        columns=[
            "Receipt_ID",
            "Entity",
            "Ground_Truth",
            "Prediction",
            "OCR_Text",
            "Source_Trace"
        ]
    )

    # --------------------------------------------------------
    # Save output files
    # --------------------------------------------------------

    output_files = {

        "training_entity_predictions_v3.csv": pred_df,

        "entity_evaluation_metrics_v3.csv": metrics,

        "training_entity_comparison_v3.csv": comparison,

        "entity_extraction_errors_v3.csv": errors_df

    }

    for filename, data in output_files.items():

        data.to_csv(
            os.path.join(OUTPUT_DIR, filename),
            index=False
        )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "v3_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "RULE-BASED ENTITY EXTRACTION V3 SUMMARY\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Training records: {len(comparison)}\n"
        )

        file.write(
            f"Total entity errors: {len(errors_df)}\n\n"
        )

        file.write(metrics.to_string(index=False))

        file.write("\n\nMETHODOLOGY NOTES\n")
        file.write("-----------------\n")

        file.write(
            "Predictions were generated from OCR_Text only.\n"
        )

        file.write(
            "Ground-truth annotations were used only for evaluation.\n"
        )

        file.write(
            "Only the training split was used for development.\n"
        )

        file.write(
            "V1 and V2 output folders were not modified.\n"
        )

        file.write(
            "Source traces are diagnostic evidence, not confidence scores.\n"
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V3 ENTITY EXTRACTION RESULTS")
    print("=" * 75)

    print(metrics.to_string(index=False))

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

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    for filename in list(output_files) + ["v3_summary.txt"]:
        print(" -", filename)

    print("\nV3 processing completed successfully.")


if __name__ == "__main__":
    main()
