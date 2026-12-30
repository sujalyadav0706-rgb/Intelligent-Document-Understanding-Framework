
import os
import re
import json
import pandas as pd

from decimal import Decimal, InvalidOperation
from datetime import datetime
from difflib import SequenceMatcher


# ============================================================
# RULE-BASED ENTITY EXTRACTION - VERSION 4 (FIXED)
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INPUT_FILE = os.path.join(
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
    "Rule_Based_Baseline_V4_Fixed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def clean_text(value):
    """Clean a single extracted value, not the complete OCR document."""

    if value is None or pd.isna(value):
        return ""

    text = str(value)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def get_lines(text):
    """Preserve and return individual OCR lines."""

    if text is None or pd.isna(text):
        return []

    return [
        line.strip()
        for line in str(text).splitlines()
        if line.strip()
    ]


def normalize_company_address(value):
    text = clean_text(value).upper()

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_date(value):
    text = clean_text(value)

    if not text:
        return ""

    return text


def normalize_total(value):
    if value is None or pd.isna(value):
        return None

    try:
        return round(float(value), 2)
    except (ValueError, TypeError):
        return None


def similarity_score(actual, predicted):

    actual = normalize_company_address(actual)
    predicted = normalize_company_address(predicted)

    if not actual or not predicted:
        return 0.0

    return SequenceMatcher(
        None,
        actual,
        predicted
    ).ratio() * 100


# ============================================================
# COMPANY EXTRACTION
# ============================================================

COMPANY_SUFFIXES = [
    "SDN BHD",
    "SDN. BHD.",
    "BERHAD",
    "BHD",
    "LIMITED",
    "LTD",
    "PTE LTD",
    "PTY LTD",
    "ENTERPRISE",
    "TRADING",
    "SDN",
]

COMPANY_TERMS = [
    "RESTAURANT",
    "RESTORAN",
    "CAFE",
    "CAFE",
    "SUPERMARKET",
    "MART",
    "STORE",
    "TRADING",
    "HARDWARE",
    "MOTOR",
    "STATIONERY",
    "PHARMACY",
    "HOTEL",
    "GALLERY",
    "SHOP",
    "SDN",
    "BERHAD",
    "SDN BHD",
]

COMPANY_EXCLUDE_TERMS = [
    "INVOICE",
    "RECEIPT",
    "TAX INVOICE",
    "CASHIER",
    "CUSTOMER",
    "TEL",
    "PHONE",
    "FAX",
    "ADDRESS",
    "JALAN",
    "JLN",
    "TAMAN",
    "JOHOR",
    "SELANGOR",
    "MALAYSIA",
    "TOTAL",
    "SUBTOTAL",
    "SUB-TOTAL",
    "DATE",
    "TIME",
    "ITEM",
    "DESCRIPTION",
    "THANK YOU",
    "GST",
    "SST",
]


def extract_company(ocr_text):

    lines = get_lines(ocr_text)

    candidates = []

    for index, line in enumerate(lines[:25]):

        upper = line.upper()
        cleaned = clean_text(line)

        if len(cleaned) < 3 or len(cleaned) > 100:
            continue

        if any(term in upper for term in COMPANY_EXCLUDE_TERMS):
            continue

        if re.search(r"\d{5,}", cleaned):
            continue

        score = 0

        # Company names usually occur near the beginning.
        score += max(0, 20 - index)

        # Legal business suffixes are strong signals.
        if any(suffix in upper for suffix in COMPANY_SUFFIXES):
            score += 30

        # Business-related terms.
        if any(term in upper for term in COMPANY_TERMS):
            score += 12

        # Uppercase text can indicate a merchant heading.
        letters = [c for c in cleaned if c.isalpha()]

        if letters:
            uppercase_ratio = (
                sum(c.isupper() for c in letters) / len(letters)
            )

            score += uppercase_ratio * 12

        # Penalise lines that look like addresses.
        if re.search(r"\b(JALAN|JLN|TAMAN|ROAD|STREET)\b", upper):
            score -= 25

        if re.search(r"\b\d{4,6}\b", upper):
            score -= 20

        # Penalise lines with excessive numeric content.
        digit_count = sum(c.isdigit() for c in cleaned)

        if digit_count > 5:
            score -= 15

        candidates.append({
            "line": cleaned,
            "score": score,
            "index": index
        })

    if not candidates:
        return "", "", []

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]

    return (
        best["line"],
        best["line"],
        candidates[:5]
    )


# ============================================================
# ADDRESS EXTRACTION
# ============================================================

ADDRESS_START_TERMS = [
    "ADDRESS",
    "NO.",
    "NO ",
    "LOT",
    "LOT ",
    "JALAN",
    "JLN",
    "TAMAN",
    "BANDAR",
    "KG ",
    "KAMPUNG",
    "PERSIARAN",
    "JALAN RAYA",
]

ADDRESS_STOP_TERMS = [
    "INVOICE",
    "RECEIPT",
    "TAX INVOICE",
    "TEL:",
    "TEL ",
    "PHONE",
    "FAX",
    "CASHIER",
    "CUSTOMER",
    "DATE:",
    "TIME:",
    "ITEM",
    "DESCRIPTION",
    "QTY",
    "QUANTITY",
    "UNIT PRICE",
    "TOTAL",
    "SUBTOTAL",
    "SUB-TOTAL",
    "GST",
    "SST",
    "PAYMENT",
    "CASH",
    "CHANGE",
    "THANK YOU",
]

ADDRESS_CONTINUATION_TERMS = [
    "JOHOR",
    "SELANGOR",
    "MELAKA",
    "KEDAH",
    "PERAK",
    "PAHANG",
    "PENANG",
    "PULAU PINANG",
    "KELANTAN",
    "TERENGGANU",
    "SABAH",
    "SARAWAK",
    "KUALA LUMPUR",
    "PUTRAJAYA",
    "MALAYSIA",
    "BAHRU",
]


def is_address_line(line):

    upper = line.upper()

    if re.search(r"\b\d{5}\b", upper):
        return True

    if any(term in upper for term in ADDRESS_CONTINUATION_TERMS):
        return True

    if re.search(r"\b(JALAN|JLN|TAMAN|BANDAR|LOT|NO\.)\b", upper):
        return True

    return False


def extract_address(ocr_text):

    lines = get_lines(ocr_text)

    if not lines:
        return "", "", []

    start_index = None

    # Find the first likely address line.
    for index, line in enumerate(lines[:35]):

        upper = line.upper()

        if any(
            term in upper
            for term in ADDRESS_START_TERMS
        ):
            start_index = index
            break

        # A postcode can also indicate an address.
        if re.search(r"\b\d{5}\b", upper):
            start_index = index
            break

    if start_index is None:
        return "", "", []

    selected = []

    for index in range(
        start_index,
        min(start_index + 9, len(lines))
    ):

        line = lines[index]
        upper = line.upper()

        if index > start_index:

            if any(
                term in upper
                for term in ADDRESS_STOP_TERMS
            ):
                break

            # Stop when the line is unrelated to the address.
            if (
                not is_address_line(line)
                and not re.search(r"[A-Z]{2,}", upper)
                and not re.search(r"\d", line)
            ):
                break

        selected.append(line)

    address = clean_text(" ".join(selected))

    return address, lines[start_index], selected


# ============================================================
# DATE EXTRACTION
# ============================================================

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
    r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
    r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
]

DATE_LABELS = [
    "DATE",
    "INVOICE DATE",
    "RECEIPT DATE",
    "TRANS DATE",
    "TRANSACTION DATE",
]

DATE_NEGATIVE_LABELS = [
    "EXPIRY",
    "EXPIRE",
    "BIRTH",
    "DOB",
    "DUE DATE",
    "DELIVERY DATE",
]


def parse_date_candidate(candidate):

    candidate = clean_text(candidate)

    formats = [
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
        "%b %d, %Y",
        "%B %d, %Y",
        "%b %d %Y",
        "%B %d %Y",
    ]

    for fmt in formats:

        try:
            parsed = datetime.strptime(candidate, fmt)

            if 2000 <= parsed.year <= 2035:
                return parsed.strftime("%Y-%m-%d")

        except ValueError:
            continue

    return None


def extract_date(ocr_text):

    lines = get_lines(ocr_text)

    candidates = []

    for index, line in enumerate(lines):

        upper = line.upper()

        matches = []

        for pattern in DATE_PATTERNS:
            matches.extend(
                re.findall(pattern, line, flags=re.IGNORECASE)
            )

        for candidate in matches:

            normalized = parse_date_candidate(candidate)

            if not normalized:
                continue

            score = 0

            if any(label in upper for label in DATE_LABELS):
                score += 25

            if any(
                label in upper
                for label in DATE_NEGATIVE_LABELS
            ):
                score -= 40

            score += max(0, 10 - index)

            candidates.append({
                "date": normalized,
                "source": line,
                "score": score
            })

    if not candidates:
        return "", "", []

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]

    return (
        best["date"],
        best["source"],
        candidates[:10]
    )


# ============================================================
# TOTAL EXTRACTION
# ============================================================

POSITIVE_TOTAL_LABELS = [
    ("GRAND TOTAL", 35),
    ("TOTAL PAYABLE", 35),
    ("AMOUNT DUE", 32),
    ("NETT TOTAL", 32),
    ("NET TOTAL", 32),
    ("TOTAL ROUNDED", 30),
    ("ROUNDED TOTAL", 30),
    ("TOTAL AMOUNT", 28),
    ("TOTAL SALES", 26),
    ("TOTAL INCLUSIVE", 28),
    ("TOTAL AFTER ADJ", 32),
    ("TOTAL", 15),
    ("NETT", 12),
]

NEGATIVE_TOTAL_LABELS = [
    ("SUBTOTAL", -30),
    ("SUB-TOTAL", -30),
    ("SUB TOTAL", -30),
    ("CASH", -20),
    ("CHANGE", -25),
    ("TENDER", -20),
    ("AMOUNT COLLECTED", -30),
    ("TOTAL COLLECTED", -30),
    ("TAX", -20),
    ("GST", -15),
    ("SST", -15),
    ("SERVICE CHARGE", -20),
    ("DISCOUNT", -20),
    ("ROUNDING", -10),
]


def parse_amount(raw_amount):

    value = clean_text(raw_amount)

    if not value:
        return None

    value = value.replace("RM", "")
    value = value.replace("$", "")
    value = value.replace(" ", "")

    # Remove thousands separators while retaining decimal point.
    if "," in value and "." in value:

        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "")
            value = value.replace(",", ".")

        else:
            value = value.replace(",", "")

    elif "," in value:

        parts = value.split(",")

        if len(parts) == 2 and len(parts[-1]) <= 2:
            value = value.replace(",", ".")
        else:
            value = value.replace(",", "")

    try:

        amount = Decimal(value)

        if not amount.is_finite():
            return None

        return amount.quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError):
        return None


def find_amounts(line):

    # Capture common currency and decimal formats.
    pattern = (
        r"(?<![A-Za-z])"
        r"(?:RM\s*)?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,]\d{1,2})?"
        r"(?!\d)"
    )

    results = []

    for match in re.finditer(pattern, line, flags=re.IGNORECASE):

        raw = match.group(0)
        amount = parse_amount(raw)

        if amount is None:
            continue

        results.append({
            "raw": raw,
            "amount": amount,
            "start": match.start(),
            "end": match.end()
        })

    return results


def extract_total(ocr_text):

    lines = get_lines(ocr_text)

    candidates = []

    for index, line in enumerate(lines):

        upper = line.upper()

        amounts = find_amounts(line)

        if not amounts:
            continue

        score = 0

        for label, points in POSITIVE_TOTAL_LABELS:

            if label in upper:
                score = max(score, points)

        for label, points in NEGATIVE_TOTAL_LABELS:

            if label in upper:
                score += points

        # Prefer a clear decimal amount.
        for amount_info in amounts:

            amount = amount_info["amount"]

            candidate_score = score

            if amount > 0:
                candidate_score += 3
            else:
                candidate_score -= 15

            if amount == amount.to_integral_value():
                candidate_score -= 2

            # A labelled amount near the beginning of a line
            # is often the primary amount.
            if amount_info["start"] < 15:
                candidate_score += 2

            # Prefer amounts on lines containing total labels.
            if "TOTAL" in upper:
                candidate_score += 5

            # Penalise long strings that may be IDs.
            if len(amount_info["raw"]) > 12:
                candidate_score -= 20

            # Small preference for lines closer to the middle
            # of the receipt rather than its final payment area.
            candidate_score += max(0, 5 - abs(index - 15) // 5)

            candidates.append({
                "amount": amount,
                "source": line,
                "score": candidate_score,
                "index": index,
                "raw": amount_info["raw"]
            })

    if not candidates:
        return None, "", []

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]

    return (
        float(best["amount"]),
        best["source"],
        candidates[:15]
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_entity(
    entity_name,
    ground_truth_values,
    predicted_values
):

    valid_indices = [
        i
        for i, value in enumerate(ground_truth_values)
        if value is not None and not pd.isna(value)
        and clean_text(value) != ""
    ]

    valid_count = len(valid_indices)

    prediction_count = 0
    exact_matches = 0
    similarity_values = []

    for i in valid_indices:

        actual = ground_truth_values[i]
        predicted = predicted_values[i]

        if predicted is None or pd.isna(predicted):
            continue

        if entity_name == "Total":

            actual_value = normalize_total(actual)
            predicted_value = normalize_total(predicted)

            if predicted_value is None:
                continue

            prediction_count += 1

            if actual_value == predicted_value:
                exact_matches += 1

        else:

            actual_value = clean_text(actual)
            predicted_value = clean_text(predicted)

            if not predicted_value:
                continue

            prediction_count += 1

            if entity_name in ["Company", "Address"]:

                if (
                    normalize_company_address(actual_value)
                    == normalize_company_address(predicted_value)
                ):
                    exact_matches += 1

                similarity_values.append(
                    similarity_score(
                        actual_value,
                        predicted_value
                    )
                )

            else:

                if normalize_date(actual_value) == normalize_date(predicted_value):
                    exact_matches += 1

    precision = (
        exact_matches / prediction_count
        if prediction_count else 0
    )

    recall = (
        exact_matches / valid_count
        if valid_count else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    exact_match_rate = (
        exact_matches / valid_count * 100
        if valid_count else 0
    )

    mean_similarity = (
        sum(similarity_values) / len(similarity_values)
        if similarity_values else None
    )

    return {
        "Entity": entity_name,
        "Valid_Ground_Truth": valid_count,
        "Non_Empty_Predictions": prediction_count,
        "Exact_Matches": exact_matches,
        "Exact_Match_Rate_Percent": round(exact_match_rate, 2),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "Mean_Fuzzy_Similarity_Percent": (
            round(mean_similarity, 2)
            if mean_similarity is not None
            else None
        )
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("RULE-BASED ENTITY EXTRACTION - VERSION 4 FIXED")
    print("=" * 75)

    print("\nLoading V3 training comparison data...")

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Training records loaded: {len(df)}")

    required_columns = [
        "Receipt_ID",
        "OCR_Text",
        "Company",
        "Address",
        "Date_Normalized",
        "Total_Normalized"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # IMPORTANT:
    # Do NOT call clean_text() on OCR_Text.
    # This preserves original line breaks for extraction.
    df["OCR_Text"] = df["OCR_Text"].fillna("").astype(str)

    print("\nGenerating predictions from OCR text only...")

    company_predictions = []
    company_sources = []
    company_traces = []

    address_predictions = []
    address_sources = []
    address_traces = []

    date_predictions = []
    date_sources = []
    date_traces = []

    total_predictions = []
    total_sources = []
    total_traces = []

    for index, row in df.iterrows():

        ocr_text = row["OCR_Text"]

        # Each extractor receives original OCR text with newlines.
        company, company_source, company_trace = extract_company(
            ocr_text
        )

        address, address_source, address_trace = extract_address(
            ocr_text
        )

        date, date_source, date_trace = extract_date(
            ocr_text
        )

        total, total_source, total_trace = extract_total(
            ocr_text
        )

        company_predictions.append(company)
        company_sources.append(company_source)
        company_traces.append(
            json.dumps(company_trace, ensure_ascii=False)
        )

        address_predictions.append(address)
        address_sources.append(address_source)
        address_traces.append(
            json.dumps(address_trace, ensure_ascii=False)
        )

        date_predictions.append(date)
        date_sources.append(date_source)
        date_traces.append(
            json.dumps(date_trace, ensure_ascii=False)
        )

        total_predictions.append(total)
        total_sources.append(total_source)
        total_traces.append(
            json.dumps(total_trace, ensure_ascii=False, default=str)
        )

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(df)} receipts"
            )

    # Store predictions and source information.
    df["Company_Predicted"] = company_predictions
    df["Company_Source_Line"] = company_sources
    df["Company_Trace"] = company_traces

    df["Address_Predicted"] = address_predictions
    df["Address_Source_Line"] = address_sources
    df["Address_Trace"] = address_traces

    df["Date_Predicted"] = date_predictions
    df["Date_Source_Line"] = date_sources
    df["Date_Trace"] = date_traces

    df["Total_Predicted"] = total_predictions
    df["Total_Source_Line"] = total_sources
    df["Total_Trace"] = total_traces

    # Save predictions.
    prediction_file = os.path.join(
        OUTPUT_DIR,
        "training_entity_predictions_v4_fixed.csv"
    )

    df.to_csv(
        prediction_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Evaluate each entity.
    metrics = []

    metrics.append(
        evaluate_entity(
            "Company",
            df["Company"].tolist(),
            df["Company_Predicted"].tolist()
        )
    )

    metrics.append(
        evaluate_entity(
            "Address",
            df["Address"].tolist(),
            df["Address_Predicted"].tolist()
        )
    )

    metrics.append(
        evaluate_entity(
            "Date",
            df["Date_Normalized"].tolist(),
            df["Date_Predicted"].tolist()
        )
    )

    metrics.append(
        evaluate_entity(
            "Total",
            df["Total_Normalized"].tolist(),
            df["Total_Predicted"].tolist()
        )
    )

    metrics_df = pd.DataFrame(metrics)

    metrics_file = os.path.join(
        OUTPUT_DIR,
        "entity_evaluation_metrics_v4_fixed.csv"
    )

    metrics_df.to_csv(
        metrics_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate error records.
    error_records = []

    entity_columns = [
        ("Company", "Company_Predicted", "Company_Source_Line"),
        ("Address", "Address_Predicted", "Address_Source_Line"),
        ("Date", "Date_Predicted", "Date_Source_Line"),
        ("Total", "Total_Predicted", "Total_Source_Line")
    ]

    ground_truth_columns = {
        "Company": "Company",
        "Address": "Address",
        "Date": "Date_Normalized",
        "Total": "Total_Normalized"
    }

    for _, row in df.iterrows():

        for entity, prediction_column, source_column in entity_columns:

            actual = row[ground_truth_columns[entity]]
            predicted = row[prediction_column]

            if actual is None or pd.isna(actual):
                continue

            if clean_text(actual) == "":
                continue

            if entity == "Total":

                actual_value = normalize_total(actual)
                predicted_value = normalize_total(predicted)

                is_correct = (
                    predicted_value is not None
                    and actual_value == predicted_value
                )

            elif entity in ["Company", "Address"]:

                is_correct = (
                    normalize_company_address(actual)
                    == normalize_company_address(predicted)
                    and clean_text(predicted) != ""
                )

            else:

                is_correct = (
                    normalize_date(actual)
                    == normalize_date(predicted)
                    and clean_text(predicted) != ""
                )

            if not is_correct:

                error_records.append({
                    "Receipt_ID": row["Receipt_ID"],
                    "Entity": entity,
                    "Ground_Truth": actual,
                    "Prediction": predicted,
                    "OCR_Source_Line": row[source_column],
                    "OCR_Text": row["OCR_Text"]
                })

    errors_df = pd.DataFrame(error_records)

    errors_file = os.path.join(
        OUTPUT_DIR,
        "entity_extraction_errors_v4_fixed.csv"
    )

    errors_df.to_csv(
        errors_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Save summary.
    summary_file = os.path.join(
        OUTPUT_DIR,
        "v4_fixed_summary.txt"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("=" * 75 + "\n")
        file.write("RULE-BASED ENTITY EXTRACTION - V4 FIXED SUMMARY\n")
        file.write("=" * 75 + "\n\n")

        file.write(f"Training records: {len(df)}\n")
        file.write(
            "OCR line breaks preserved: YES\n"
        )
        file.write(
            "Prediction source: OCR text only\n"
        )
        file.write(
            "Ground truth used only for evaluation\n\n"
        )

        file.write(metrics_df.to_string(index=False))
        file.write("\n\n")

        file.write(
            f"Total entity errors: {len(errors_df)}\n"
        )

        file.write("\nPrediction coverage:\n")

        for entity, prediction_column, _ in entity_columns:

            count = sum(
                clean_text(value) != ""
                for value in df[prediction_column]
            )

            file.write(
                f"{entity}: {count}/{len(df)}\n"
            )

    # Display results.
    print("\n" + "=" * 75)
    print("V4 FIXED ENTITY EXTRACTION RESULTS")
    print("=" * 75)

    print(
        metrics_df.to_string(index=False)
    )

    print(
        f"\nTotal entity errors: {len(errors_df)}"
    )

    print("\nPrediction coverage:")

    for entity, prediction_column, _ in entity_columns:

        count = sum(
            clean_text(value) != ""
            for value in df[prediction_column]
        )

        print(
            f"{entity}: {count}/{len(df)}"
        )

    print("\nOutput files saved:")
    print(OUTPUT_DIR)

    print("\nV4 FIXED processing completed successfully!")


if __name__ == "__main__":
    main()
