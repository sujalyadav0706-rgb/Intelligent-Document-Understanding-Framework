
import os
import re
import json
import pandas as pd

from decimal import Decimal, InvalidOperation
from datetime import datetime
from difflib import SequenceMatcher


# ============================================================
# RULE-BASED ENTITY EXTRACTION - VERSION 5
# V3-BASED IMPROVEMENT EXPERIMENT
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
    "Rule_Based_Baseline_V5"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def clean_text(value):

    if value is None or pd.isna(value):
        return ""

    text = str(value)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def get_lines(ocr_text):

    if ocr_text is None or pd.isna(ocr_text):
        return []

    return [
        line.strip()
        for line in str(ocr_text).splitlines()
        if line.strip()
    ]


def normalize_text(value):

    text = clean_text(value).upper()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_date(value):

    return clean_text(value)


def normalize_amount(value):

    if value is None or pd.isna(value):
        return None

    try:
        return round(float(value), 2)

    except (ValueError, TypeError):
        return None


def fuzzy_similarity(actual, predicted):

    actual = normalize_text(actual)
    predicted = normalize_text(predicted)

    if not actual or not predicted:
        return 0.0

    return SequenceMatcher(
        None,
        actual,
        predicted
    ).ratio() * 100


# ============================================================
# 2. COMPANY EXTRACTION - V5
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
]

COMPANY_BUSINESS_TERMS = [
    "RESTAURANT",
    "RESTORAN",
    "CAFE",
    "SUPERMARKET",
    "MART",
    "HARDWARE",
    "MOTOR",
    "STATIONERY",
    "PHARMACY",
    "HOTEL",
    "GALLERY",
    "TRADING",
    "ENTERPRISE",
    "SHOP",
    "SDN",
    "BERHAD",
]

COMPANY_NEGATIVE_TERMS = [
    "INVOICE",
    "RECEIPT",
    "TAX INVOICE",
    "CASHIER",
    "CUSTOMER",
    "TEL:",
    "TEL ",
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
    "DATE",
    "TIME",
    "ITEM",
    "DESCRIPTION",
    "THANK YOU",
    "GST",
    "SST",
    "PAYMENT",
    "CASH",
]


def extract_company(ocr_text):

    lines = get_lines(ocr_text)

    candidates = []

    for index, line in enumerate(lines[:25]):

        upper = line.upper()
        candidate = clean_text(line)

        if len(candidate) < 3 or len(candidate) > 100:
            continue

        if any(
            term in upper
            for term in COMPANY_NEGATIVE_TERMS
        ):
            continue

        # Reject lines dominated by long numeric identifiers.
        if re.search(r"\d{7,}", candidate):
            continue

        score = 0

        # Prefer company names near the top.
        score += max(0, 22 - index)

        # Legal suffixes are strong company indicators.
        if any(
            suffix in upper
            for suffix in COMPANY_SUFFIXES
        ):
            score += 35

        # Business-related terms.
        for term in COMPANY_BUSINESS_TERMS:

            if term in upper:
                score += 10
                break

        # Uppercase ratio.
        letters = [
            char for char in candidate
            if char.isalpha()
        ]

        if letters:

            uppercase_ratio = (
                sum(char.isupper() for char in letters)
                / len(letters)
            )

            score += uppercase_ratio * 12

        # Penalise address-like content.
        if re.search(
            r"\b(JALAN|JLN|TAMAN|BANDAR|ROAD|STREET)\b",
            upper
        ):
            score -= 30

        if re.search(r"\b\d{5}\b", upper):
            score -= 25

        # Penalise excessive numeric content.
        digit_count = sum(
            char.isdigit() for char in candidate
        )

        if digit_count > 4:
            score -= 15

        # Penalise very short candidates.
        if len(candidate) < 6:
            score -= 5

        # Prefer candidates with more than one word.
        if len(candidate.split()) >= 2:
            score += 3

        candidates.append({
            "candidate": candidate,
            "score": round(score, 2),
            "line_number": index + 1,
            "source": line
        })

    if not candidates:
        return "", "", []

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = candidates[0]

    return (
        best["candidate"],
        best["source"],
        candidates[:10]
    )


# ============================================================
# 3. ADDRESS EXTRACTION - V5
# ============================================================

ADDRESS_START_TERMS = [
    "ADDRESS:",
    "ADDRESS",
    "JALAN",
    "JLN",
    "NO.",
    "LOT",
    "TAMAN",
    "BANDAR",
    "PERSIARAN",
    "KG ",
    "KAMPUNG",
]

ADDRESS_STOP_TERMS = [
    "INVOICE",
    "RECEIPT",
    "TAX INVOICE",
    "CASHIER",
    "CUSTOMER",
    "TEL:",
    "TEL ",
    "PHONE",
    "FAX",
    "DATE:",
    "TIME:",
    "DESCRIPTION",
    "QUANTITY",
    "UNIT PRICE",
    "SUBTOTAL",
    "SUB-TOTAL",
    "GRAND TOTAL",
    "TOTAL PAYABLE",
    "PAYMENT",
    "CHANGE",
    "THANK YOU",
]

MALAYSIAN_STATES = [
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
    "NEGERI SEMBILAN",
    "PERLIS",
    "KUALA LUMPUR",
    "PUTRAJAYA",
]

ADDRESS_CONTINUATION_TERMS = [
    "MALAYSIA",
    "BAHRU",
    "DARUL",
    "JAYA",
    "HEIGHTS",
    "UTAMA",
    "PERDANA",
    "TENGAH",
    "BARU",
]


def is_postcode_line(line):

    return bool(
        re.search(r"\b\d{5}\b", line)
    )


def is_state_line(line):

    upper = line.upper()

    return any(
        state in upper
        for state in MALAYSIAN_STATES
    )


def is_address_start(line):

    upper = line.upper()

    if any(
        term in upper
        for term in ADDRESS_START_TERMS
    ):
        return True

    if is_postcode_line(upper):
        return True

    return False


def is_address_continuation(line):

    upper = line.upper()

    if is_postcode_line(upper):
        return True

    if is_state_line(upper):
        return True

    if any(
        term in upper
        for term in ADDRESS_CONTINUATION_TERMS
    ):
        return True

    if re.search(
        r"\b(JALAN|JLN|TAMAN|BANDAR|LOT|PERSIARAN)\b",
        upper
    ):
        return True

    # Lines with street numbers and alphabetic text.
    if (
        re.search(r"\d", upper)
        and re.search(r"[A-Z]{2,}", upper)
        and len(upper) <= 90
    ):
        return True

    return False


def extract_address(ocr_text):

    lines = get_lines(ocr_text)

    if not lines:
        return "", "", []

    possible_starts = []

    for index, line in enumerate(lines[:35]):

        upper = line.upper()

        if not is_address_start(line):
            continue

        # Avoid lines that are clearly document metadata.
        if any(
            term in upper
            for term in [
                "INVOICE NO",
                "INVOICE NUMBER",
                "RECEIPT NO",
                "RECEIPT NUMBER",
                "CUSTOMER NO",
            ]
        ):
            continue

        score = 0

        if "JALAN" in upper or "JLN" in upper:
            score += 30

        if "TAMAN" in upper:
            score += 25

        if "ADDRESS" in upper:
            score += 25

        if re.search(r"\bNO\.\s*\d+", upper):
            score += 20

        if "LOT" in upper:
            score += 15

        if is_postcode_line(upper):
            score += 20

        if is_state_line(upper):
            score += 10

        # Address blocks generally occur near the top.
        score += max(0, 15 - index)

        # Reject lines dominated by invoice/document IDs.
        if re.search(
            r"(INVOICE|RECEIPT)\s*(NO|NUMBER)",
            upper
        ):
            score -= 40

        possible_starts.append({
            "index": index,
            "line": line,
            "score": score
        })

    if not possible_starts:
        return "", "", []

    possible_starts.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best_start = possible_starts[0]["index"]

    selected = []

    for index in range(
        best_start,
        min(best_start + 9, len(lines))
    ):

        line = lines[index]
        upper = line.upper()

        if index > best_start:

            if any(
                term in upper
                for term in ADDRESS_STOP_TERMS
            ):
                break

            # Stop when the following line does not appear
            # to belong to the address.
            if not is_address_continuation(line):

                if selected and (
                    is_postcode_line(selected[-1])
                    or is_state_line(selected[-1])
                ):
                    break

                if re.search(r"\b\d{5}\b", upper):
                    pass

                elif len(line) > 90:
                    break

                elif not re.search(
                    r"[A-Za-z]",
                    line
                ):
                    break

        selected.append(line)

        # A postcode followed by a state often completes
        # the address block.
        if (
            is_postcode_line(line)
            and index + 1 < len(lines)
            and is_state_line(lines[index + 1])
        ):
            selected.append(lines[index + 1])
            break

    address = clean_text(" ".join(selected))

    return (
        address,
        lines[best_start],
        selected
    )


# ============================================================
# 4. DATE EXTRACTION - V5
# ============================================================

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
    r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
    r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
]

DATE_POSITIVE_TERMS = [
    "DATE",
    "INVOICE DATE",
    "RECEIPT DATE",
    "TRANS DATE",
    "TRANSACTION DATE",
]

DATE_NEGATIVE_TERMS = [
    "EXPIRY",
    "EXPIRE",
    "BIRTH",
    "DOB",
    "DUE DATE",
    "DELIVERY DATE",
]


def parse_date(candidate):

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

            parsed = datetime.strptime(
                candidate,
                fmt
            )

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
                re.findall(
                    pattern,
                    line,
                    flags=re.IGNORECASE
                )
            )

        for candidate in matches:

            normalized = parse_date(candidate)

            if not normalized:
                continue

            score = 0

            if any(
                term in upper
                for term in DATE_POSITIVE_TERMS
            ):
                score += 30

            if any(
                term in upper
                for term in DATE_NEGATIVE_TERMS
            ):
                score -= 45

            # Prefer dates near the receipt header.
            score += max(0, 12 - index)

            # Dates on lines explicitly marked as invoice
            # or receipt dates receive an additional preference.
            if "INVOICE DATE" in upper:
                score += 10

            if "RECEIPT DATE" in upper:
                score += 10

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
# 5. TOTAL EXTRACTION - V5
# ============================================================

POSITIVE_TOTAL_LABELS = [
    ("GRAND TOTAL", 45),
    ("TOTAL PAYABLE", 48),
    ("AMOUNT DUE", 45),
    ("NETT TOTAL", 42),
    ("NET TOTAL", 40),
    ("TOTAL ROUNDED", 38),
    ("ROUNDED TOTAL", 38),
    ("TOTAL AFTER ADJ", 45),
    ("TOTAL INCLUSIVE", 42),
    ("TOTAL AMOUNT", 35),
    ("TOTAL SALES", 32),
    ("NETT", 20),
    ("TOTAL", 18),
]

NEGATIVE_TOTAL_LABELS = [
    ("SUBTOTAL", -35),
    ("SUB-TOTAL", -35),
    ("SUB TOTAL", -35),
    ("AMOUNT COLLECTED", -45),
    ("TOTAL COLLECTED", -45),
    ("CASH", -30),
    ("CHANGE", -40),
    ("TENDER", -35),
    ("GST", -18),
    ("SST", -18),
    ("SERVICE CHARGE", -25),
    ("DISCOUNT", -25),
    ("ROUNDING", -15),
    ("QUANTITY", -45),
    ("QTY", -40),
    ("UNIT PRICE", -35),
]


def parse_amount(raw):

    value = clean_text(raw).upper()

    value = value.replace("RM", "")
    value = value.replace("$", "")
    value = value.replace(" ", "")

    if not value:
        return None

    # Handle thousands and decimal separators.
    if "," in value and "." in value:

        if value.rfind(",") > value.rfind("."):

            value = value.replace(".", "")
            value = value.replace(",", ".")

        else:

            value = value.replace(",", "")

    elif "," in value:

        parts = value.split(",")

        if len(parts) == 2 and len(parts[-1]) in [1, 2]:

            value = value.replace(",", ".")

        else:

            value = value.replace(",", "")

    try:

        amount = Decimal(value)

        if not amount.is_finite():
            return None

        return amount.quantize(
            Decimal("0.01")
        )

    except (InvalidOperation, ValueError):
        return None


def find_amounts(line):

    pattern = (
        r"(?<![A-Za-z])"
        r"(?:RM\s*)?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:[.,]\d{1,2})?"
        r"(?!\d)"
    )

    results = []

    for match in re.finditer(
        pattern,
        line,
        flags=re.IGNORECASE
    ):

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


def score_total_line(line, amount_info, index, previous_line=""):

    upper = line.upper()
    previous_upper = previous_line.upper()

    combined_context = (
        previous_upper + " " + upper
    ).strip()

    score = 0

    # Positive label scoring.
    for label, points in POSITIVE_TOTAL_LABELS:

        if label in upper:

            score = max(
                score,
                points
            )

    # Allow a total label on the previous line
    # when its amount appears on the next line.
    if not score:

        for label, points in POSITIVE_TOTAL_LABELS:

            if label in previous_upper:

                score = max(
                    score,
                    points - 5
                )

    # Negative label scoring.
    for label, points in NEGATIVE_TOTAL_LABELS:

        if label in upper:

            # Do not penalise GST when the line explicitly
            # indicates an inclusive payable total.
            if (
                label in ["GST", "SST"]
                and any(
                    term in upper
                    for term in [
                        "INCLUSIVE",
                        "INCL",
                        "AFTER ADJ",
                    ]
                )
            ):
                continue

            score += points

    # Reject quantity and unit-price context.
    if "QTY" in combined_context or "QUANTITY" in combined_context:
        score -= 35

    if "UNIT PRICE" in combined_context:
        score -= 30

    amount = amount_info["amount"]

    # A positive amount is more plausible than zero/negative.
    if amount > 0:
        score += 5
    else:
        score -= 35

    # Prefer amounts with decimal cents.
    if amount != amount.to_integral_value():
        score += 7
    else:
        score -= 3

    # Penalise unusually long numeric values.
    if len(amount_info["raw"]) > 12:
        score -= 30

    # Penalise very large values, but do not reject them
    # automatically because receipt amounts vary.
    if amount > Decimal("100000"):
        score -= 25

    elif amount > Decimal("10000"):
        score -= 12

    # A clearly labelled total is more useful than an
    # unlabelled number.
    if "TOTAL" in upper:
        score += 8

    if "PAYABLE" in upper:
        score += 12

    if "AMOUNT DUE" in upper:
        score += 12

    # Prefer amount values that occur later on the line.
    if amount_info["start"] < 5:
        score -= 2

    # Avoid selecting a number from the receipt header.
    if index < 2 and not any(
        term in upper
        for term in ["TOTAL", "PAYABLE", "NETT"]
    ):
        score -= 10

    return score


def extract_total(ocr_text):

    lines = get_lines(ocr_text)

    candidates = []

    for index, line in enumerate(lines):

        amounts = find_amounts(line)

        if not amounts:
            continue

        previous_line = (
            lines[index - 1]
            if index > 0
            else ""
        )

        for amount_info in amounts:

            score = score_total_line(
                line,
                amount_info,
                index,
                previous_line
            )

            candidates.append({
                "amount": amount_info["amount"],
                "source": line,
                "score": score,
                "line_number": index + 1,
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
        candidates[:20]
    )


# ============================================================
# 6. ENTITY EVALUATION
# ============================================================

def evaluate_entity(
    entity,
    actual_values,
    predicted_values
):

    valid_indices = [
        index
        for index, actual in enumerate(actual_values)
        if actual is not None
        and not pd.isna(actual)
        and clean_text(actual) != ""
    ]

    valid_count = len(valid_indices)

    prediction_count = 0
    exact_matches = 0
    similarities = []

    for index in valid_indices:

        actual = actual_values[index]
        predicted = predicted_values[index]

        if predicted is None or pd.isna(predicted):
            continue

        if entity == "Total":

            actual_value = normalize_amount(actual)
            predicted_value = normalize_amount(predicted)

            if predicted_value is None:
                continue

            prediction_count += 1

            if actual_value == predicted_value:
                exact_matches += 1

        elif entity in ["Company", "Address"]:

            actual_value = clean_text(actual)
            predicted_value = clean_text(predicted)

            if not predicted_value:
                continue

            prediction_count += 1

            if normalize_text(actual_value) == normalize_text(predicted_value):
                exact_matches += 1

            similarities.append(
                fuzzy_similarity(
                    actual_value,
                    predicted_value
                )
            )

        else:

            actual_value = normalize_date(actual)
            predicted_value = normalize_date(predicted)

            if not predicted_value:
                continue

            prediction_count += 1

            if actual_value == predicted_value:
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

    exact_rate = (
        exact_matches / valid_count * 100
        if valid_count else 0
    )

    mean_similarity = (
        sum(similarities) / len(similarities)
        if similarities else None
    )

    return {
        "Entity": entity,
        "Valid_Ground_Truth": valid_count,
        "Non_Empty_Predictions": prediction_count,
        "Exact_Matches": exact_matches,
        "Exact_Match_Rate_Percent": round(exact_rate, 2),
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
# 7. ERROR ANALYSIS
# ============================================================

def is_correct_prediction(entity, actual, predicted):

    if actual is None or pd.isna(actual):
        return True

    if clean_text(actual) == "":
        return True

    if predicted is None or pd.isna(predicted):
        return False

    if entity in ["Company", "Address"]:

        return (
            normalize_text(actual)
            == normalize_text(predicted)
        )

    if entity == "Date":

        return (
            normalize_date(actual)
            == normalize_date(predicted)
        )

    if entity == "Total":

        return (
            normalize_amount(actual)
            == normalize_amount(predicted)
        )

    return False


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)
    print("RULE-BASED ENTITY EXTRACTION - VERSION 5")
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
        "Total_Normalized",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Preserve original OCR text and line breaks.
    df["OCR_Text"] = (
        df["OCR_Text"]
        .fillna("")
        .astype(str)
    )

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

        company, company_source, company_trace = (
            extract_company(ocr_text)
        )

        address, address_source, address_trace = (
            extract_address(ocr_text)
        )

        date, date_source, date_trace = (
            extract_date(ocr_text)
        )

        total, total_source, total_trace = (
            extract_total(ocr_text)
        )

        company_predictions.append(company)
        company_sources.append(company_source)
        company_traces.append(
            json.dumps(
                company_trace,
                ensure_ascii=False
            )
        )

        address_predictions.append(address)
        address_sources.append(address_source)
        address_traces.append(
            json.dumps(
                address_trace,
                ensure_ascii=False
            )
        )

        date_predictions.append(date)
        date_sources.append(date_source)
        date_traces.append(
            json.dumps(
                date_trace,
                ensure_ascii=False
            )
        )

        total_predictions.append(total)
        total_sources.append(total_source)
        total_traces.append(
            json.dumps(
                total_trace,
                ensure_ascii=False,
                default=str
            )
        )

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/{len(df)} receipts"
            )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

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

    prediction_file = os.path.join(
        OUTPUT_DIR,
        "training_entity_predictions_v5.csv"
    )

    df.to_csv(
        prediction_file,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # EVALUATE ALL FOUR ENTITIES
    # ========================================================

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
        "entity_evaluation_metrics_v5.csv"
    )

    metrics_df.to_csv(
        metrics_file,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # SAVE COMPARISON FILE
    # ========================================================

    comparison_columns = [
        "Receipt_ID",
        "OCR_Text",
        "Company",
        "Address",
        "Date_Normalized",
        "Total_Normalized",
        "Company_Predicted",
        "Company_Source_Line",
        "Company_Trace",
        "Address_Predicted",
        "Address_Source_Line",
        "Address_Trace",
        "Date_Predicted",
        "Date_Source_Line",
        "Date_Trace",
        "Total_Predicted",
        "Total_Source_Line",
        "Total_Trace",
    ]

    comparison_df = df[comparison_columns].copy()

    comparison_file = os.path.join(
        OUTPUT_DIR,
        "training_entity_comparison_v5.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # GENERATE ERROR FILE
    # ========================================================

    entity_config = [
        (
            "Company",
            "Company",
            "Company_Predicted",
            "Company_Source_Line"
        ),
        (
            "Address",
            "Address",
            "Address_Predicted",
            "Address_Source_Line"
        ),
        (
            "Date",
            "Date_Normalized",
            "Date_Predicted",
            "Date_Source_Line"
        ),
        (
            "Total",
            "Total_Normalized",
            "Total_Predicted",
            "Total_Source_Line"
        ),
    ]

    error_records = []

    for _, row in df.iterrows():

        for (
            entity,
            actual_column,
            prediction_column,
            source_column
        ) in entity_config:

            actual = row[actual_column]
            predicted = row[prediction_column]

            correct = is_correct_prediction(
                entity,
                actual,
                predicted
            )

            if not correct:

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
        "entity_extraction_errors_v5.csv"
    )

    errors_df.to_csv(
        errors_file,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # SUMMARY REPORT
    # ========================================================

    summary_file = os.path.join(
        OUTPUT_DIR,
        "v5_summary.txt"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("=" * 75 + "\n")
        file.write("RULE-BASED ENTITY EXTRACTION - V5 SUMMARY\n")
        file.write("=" * 75 + "\n\n")

        file.write(
            f"Training records: {len(df)}\n"
        )

        file.write(
            "Prediction source: OCR text only\n"
        )

        file.write(
            "Ground truth: Evaluation only\n"
        )

        file.write(
            "OCR line breaks preserved: YES\n\n"
        )

        file.write(
            metrics_df.to_string(index=False)
        )

        file.write("\n\n")

        file.write(
            f"Total entity errors: {len(errors_df)}\n"
        )

        file.write("\nPrediction coverage:\n")

        for (
            entity,
            actual_column,
            prediction_column,
            source_column
        ) in entity_config:

            count = sum(
                clean_text(value) != ""
                for value in df[prediction_column]
            )

            file.write(
                f"{entity}: {count}/{len(df)}\n"
            )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 75)
    print("V5 ENTITY EXTRACTION RESULTS")
    print("=" * 75)

    print(
        metrics_df.to_string(index=False)
    )

    print(
        f"\nTotal entity errors: {len(errors_df)}"
    )

    print("\nPrediction coverage:")

    for (
        entity,
        actual_column,
        prediction_column,
        source_column
    ) in entity_config:

        count = sum(
            clean_text(value) != ""
            for value in df[prediction_column]
        )

        print(
            f"{entity}: {count}/{len(df)}"
        )

    print("\nOutput files saved:")
    print(OUTPUT_DIR)

    print("\nV5 processing completed successfully!")


if __name__ == "__main__":
    main()
