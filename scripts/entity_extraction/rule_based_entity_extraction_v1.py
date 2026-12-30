
import pandas as pd
import re
import json
from pathlib import Path
from datetime import datetime
from collections import Counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = Path("Output/NLP_Entity_Extraction")

OCR_FILE = BASE / "Training_OCR_PSM6" / "training_ocr_text.csv"

ANNOTATION_FILE = (
    BASE / "Annotation_Normalization_V2"
    / "sroie_normalized_annotations_v2.csv"
)

OUTPUT_DIR = BASE / "Rule_Based_Baseline_V1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def clean_text(text):
    if pd.isna(text):
        return ""

    return str(text).strip()

def normalize_comparison(text):
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def normalize_number(value):
    if pd.isna(value):
        return None

    try:
        return round(float(value), 2)
    except (ValueError, TypeError):
        return None

# ============================================================
# 3. DATE EXTRACTION
# ============================================================

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
    r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
]

def extract_date(text):
    candidates = []

    for pattern in DATE_PATTERNS:
        candidates.extend(re.findall(pattern, text, re.IGNORECASE))

    for candidate in candidates:
        candidate = candidate.strip()

        formats = [
            "%d/%m/%Y", "%d-%m-%Y",
            "%d/%m/%y", "%d-%m-%y",
            "%d %b %Y", "%d %b %y",
            "%d %B %Y", "%d %B %y",
            "%d-%b-%Y", "%d/%b/%Y",
            "%Y-%m-%d", "%Y/%m/%d",
            "%b %d, %Y", "%B %d, %Y",
            "%m/%d/%Y"
        ]

        for fmt in formats:
            try:
                parsed = datetime.strptime(candidate, fmt)
                return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue

    return None

# ============================================================
# 4. COMPANY EXTRACTION
# ============================================================

COMPANY_KEYWORDS = [
    "SDN BHD", "BERHAD", "PTE LTD", "LTD",
    "GIFT", "TRADING", "ENTERPRISE", "INTERNATIONAL",
    "RESTAURANT", "SUPERMARKET", "SDN. BHD."
]

NON_COMPANY_WORDS = [
    "RECEIPT", "TAX INVOICE", "CASH BILL",
    "INVOICE", "TEL:", "FAX:", "DOCUMENT NO"
]

def extract_company(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # Company names generally occur near the beginning.
    candidates = lines[:10]

    best_line = None
    best_score = -1

    for line in candidates:

        upper = line.upper()

        if any(word in upper for word in NON_COMPANY_WORDS):
            continue

        if len(line) < 4 or len(line) > 100:
            continue

        letters = [c for c in line if c.isalpha()]

        if not letters:
            continue

        uppercase_ratio = sum(
            c.isupper() for c in letters
        ) / len(letters)

        score = uppercase_ratio * 2

        if any(word in upper for word in COMPANY_KEYWORDS):
            score += 3

        if re.search(r"\d{5,}", line):
            score -= 2

        if len(line.split()) >= 2:
            score += 0.5

        if score > best_score:
            best_score = score
            best_line = line

    return best_line

# ============================================================
# 5. ADDRESS EXTRACTION
# ============================================================

ADDRESS_START_KEYWORDS = [
    "JALAN", "LOT ", "NO.", "NO ",
    "TAMAN", "KAWASAN", "BLOCK",
    "UNIT", "GROUND FLOOR", "LEVEL "
]

ADDRESS_STOP_KEYWORDS = [
    "TEL:", "FAX:", "PHONE",
    "RECEIPT", "TAX INVOICE", "CASH BILL",
    "INVOICE", "DATE", "CASHIER",
    "TOTAL", "CASH", "GST"
]

def extract_address(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    start_index = None

    # Find the first likely address line near the top.
    for i, line in enumerate(lines[:20]):
        upper = line.upper()

        if any(keyword in upper for keyword in ADDRESS_START_KEYWORDS):
            start_index = i
            break

    if start_index is None:
        return None

    address_lines = []

    for line in lines[start_index:start_index + 8]:

        upper = line.upper()

        if any(keyword in upper for keyword in ADDRESS_STOP_KEYWORDS):
            break

        address_lines.append(line)

    result = " ".join(address_lines).strip()

    return result if result else None

# ============================================================
# 6. TOTAL EXTRACTION
# ============================================================

MONEY_PATTERN = re.compile(
    r"(?<!\d)(?:RM|MYR|S\$|\$)?\s*"
    r"(-?\d[\d,]*[.,]\d{2})(?!\d)",
    re.IGNORECASE
)

EXCLUDED_TOTAL_KEYWORDS = [
    "SUBTOTAL", "CASH", "CHANGE",
    "ROUNDING ADJUSTMENT", "ROUNDING ADJ",
    "GST", "TAX", "SERVICE CHARGE",
    "SRV CHA", "DISCOUNT"
]

def extract_total(text):
    candidates = []

    for line in text.splitlines():

        upper = line.upper()

        amounts = MONEY_PATTERN.findall(line)

        if not amounts:
            continue

        if any(word in upper for word in EXCLUDED_TOTAL_KEYWORDS):
            continue

        # Only consider lines containing total-related words.
        if "TOTAL" not in upper and "NETT" not in upper and "NET " not in upper:
            continue

        score = 0

        if "GRAND TOTAL" in upper:
            score += 6

        if "TOTAL ROUNDED" in upper or "ROUNDED TOTAL" in upper:
            score += 5

        if "NETT TOTAL" in upper or "NET TOTAL" in upper:
            score += 5

        if "TOTAL AMOUNT" in upper:
            score += 4

        if re.search(r"\bTOTAL\b", upper):
            score += 3

        if len(amounts) > 1:
            score -= 1

        for amount in amounts:
            try:
                value = float(
                    amount.replace(",", "").replace(" ", "")
                )

                candidates.append((score, value, line.strip()))

            except ValueError:
                continue

    if not candidates:
        return None, None

    # Select the strongest contextual candidate.
    candidates.sort(key=lambda item: item[0], reverse=True)

    _, value, source_line = candidates[0]

    return round(value, 2), source_line

# ============================================================
# 7. ENTITY EXTRACTION
# ============================================================

def extract_entities(ocr_text):

    text = clean_text(ocr_text)

    company = extract_company(text)
    address = extract_address(text)
    date = extract_date(text)

    total, total_source = extract_total(text)

    return {
        "Predicted_Company": company,
        "Predicted_Address": address,
        "Predicted_Date": date,
        "Predicted_Total": total,
        "Total_Source_Line": total_source
    }

# ============================================================
# 8. LOAD AND MERGE DATA
# ============================================================

print("=" * 75)
print("RULE-BASED NLP ENTITY EXTRACTION - VERSION 1")
print("=" * 75)

ocr = pd.read_csv(OCR_FILE)
annotations = pd.read_csv(ANNOTATION_FILE)

df = pd.merge(
    ocr,
    annotations,
    on="Receipt_ID",
    how="inner",
    validate="one_to_one"
)

print("\nTraining records:", len(df))

# ============================================================
# 9. GENERATE PREDICTIONS
# ============================================================

print("\nExtracting entities...")

predictions = []

for _, row in df.iterrows():

    result = extract_entities(row["OCR_Text"])

    predictions.append({
        "Receipt_ID": row["Receipt_ID"],
        **result
    })

predictions_df = pd.DataFrame(predictions)

results = df.merge(
    predictions_df,
    on="Receipt_ID",
    validate="one_to_one"
)

# ============================================================
# 10. EXACT-MATCH EVALUATION
# ============================================================

FIELD_PAIRS = {
    "Company": ("Company", "Predicted_Company"),
    "Address": ("Address", "Predicted_Address"),
    "Date": ("Date_Normalized", "Predicted_Date"),
    "Total": ("Total_Normalized", "Predicted_Total")
}

metrics = []

for field, (actual_col, predicted_col) in FIELD_PAIRS.items():

    actual = results[actual_col]
    predicted = results[predicted_col]

    valid = actual.notna()

    actual_valid = actual[valid]
    predicted_valid = predicted[valid]

    if field in ["Company", "Address"]:

        matches = [
            normalize_comparison(a) == normalize_comparison(p)
            for a, p in zip(actual_valid, predicted_valid)
        ]

    elif field == "Date":

        matches = [
            clean_text(a) == clean_text(p)
            for a, p in zip(actual_valid, predicted_valid)
        ]

    else:

        matches = [
            normalize_number(a) == normalize_number(p)
            for a, p in zip(actual_valid, predicted_valid)
        ]

    correct = sum(matches)
    total_actual = len(actual_valid)

    predicted_count = predicted_valid.notna().sum()

    precision = (
        correct / predicted_count
        if predicted_count else 0
    )

    recall = (
        correct / total_actual
        if total_actual else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    metrics.append({
        "Entity": field,
        "Valid_Ground_Truth": total_actual,
        "Predictions_Non_Empty": predicted_count,
        "Exact_Matches": correct,
        "Exact_Match_Rate": round(
            correct / total_actual * 100, 2
        ) if total_actual else 0,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4)
    })

metrics_df = pd.DataFrame(metrics)

# ============================================================
# 11. SAVE RESULTS
# ============================================================

predictions_df.to_csv(
    OUTPUT_DIR / "training_entity_predictions_v1.csv",
    index=False
)

metrics_df.to_csv(
    OUTPUT_DIR / "entity_evaluation_metrics_v1.csv",
    index=False
)

results.to_csv(
    OUTPUT_DIR / "training_entity_comparison_v1.csv",
    index=False
)

# Save failed extractions for error analysis.
error_records = []

for field, (actual_col, predicted_col) in FIELD_PAIRS.items():

    for _, row in results.iterrows():

        actual = row[actual_col]
        predicted = row[predicted_col]

        if pd.isna(actual):
            continue

        if field in ["Company", "Address"]:
            match = (
                normalize_comparison(actual)
                == normalize_comparison(predicted)
            )

        elif field == "Date":
            match = clean_text(actual) == clean_text(predicted)

        else:
            match = (
                normalize_number(actual)
                == normalize_number(predicted)
            )

        if not match:
            error_records.append({
                "Receipt_ID": row["Receipt_ID"],
                "Entity": field,
                "Ground_Truth": actual,
                "Prediction": predicted,
                "OCR_Text": row["OCR_Text"]
            })

errors_df = pd.DataFrame(error_records)

errors_df.to_csv(
    OUTPUT_DIR / "entity_extraction_errors_v1.csv",
    index=False
)

# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("ENTITY EXTRACTION EVALUATION")
print("=" * 75)

print(metrics_df.to_string(index=False))

print("\nTotal entity errors:", len(errors_df))

print("\nOUTPUT FILES")
print("-" * 50)

for file in OUTPUT_DIR.iterdir():
    if file.is_file():
        print(file.name)

print("\nRULE-BASED EXTRACTION V1 COMPLETED")