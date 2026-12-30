
import os
import re
import pandas as pd
import numpy as np

# ============================================================
# RULE-BASED ENTITY EXTRACTION - VERSION 8.1
#
# Company : V6
# Address : V6
# Date    : V6
# Total   : V8.1 + V6 FALLBACK
#
# Extraction uses OCR text and V6 predictions.
# Ground truth is used ONLY for evaluation.
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

V3_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V3",
    "training_entity_comparison_v3.csv"
)

V6_FILE = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V6",
    "training_entity_comparison_v6.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V8_1"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_ACCEPT_SCORE = 7
MIN_SCORE_MARGIN = 2


# ============================================================
# 1. TEXT AND NUMBER UTILITIES
# ============================================================

def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value)


def normalize_number(value):

    if pd.isna(value):
        return None

    try:

        number = float(
            str(value).replace(",", "").strip()
        )

        if not np.isfinite(number):
            return None

        return round(number, 2)

    except (ValueError, TypeError):

        return None


def parse_amount(raw):

    value = re.sub(r"\s+", "", str(raw))

    if not value:
        return None

    if "," in value and "." in value:

        if value.rfind(",") > value.rfind("."):

            value = value.replace(".", "")
            value = value.replace(",", ".")

        else:

            value = value.replace(",", "")

    elif "," in value:

        parts = value.split(",")

        if len(parts) == 2 and len(parts[1]) in (1, 2):

            value = parts[0] + "." + parts[1]

        else:

            value = value.replace(",", "")

    elif "." in value:

        parts = value.split(".")

        if len(parts) == 2 and len(parts[1]) in (1, 2):

            pass

        else:

            value = value.replace(".", "")

    try:

        number = float(value)

        if not np.isfinite(number):
            return None

        if number <= 0 or number > 10000000:
            return None

        return round(number, 2)

    except ValueError:

        return None


# ============================================================
# 2. AMOUNT CANDIDATE EXTRACTION
# ============================================================

AMOUNT_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\d{1,3}(?:,\d{3})+|\d{1,7})"
    r"(?:\s*[.,]\s*\d{1,2})?"
    r"(?!\d)"
)


def extract_candidates(ocr_text):

    lines = ocr_text.splitlines()

    candidates = []

    for line_index, line in enumerate(lines):

        line = line.strip()

        if not line:
            continue

        lower = line.lower()

        # Avoid dates.
        if re.search(
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            lower
        ):

            continue

        # Avoid time values.
        if re.search(
            r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
            lower
        ):

            continue

        matches = list(
            AMOUNT_PATTERN.finditer(line)
        )

        for match in matches:

            raw = match.group(0)

            before = line[:match.start()]
            after = line[match.end():].lstrip()

            # Reject percentages.
            if after.startswith("%"):
                continue

            if before.rstrip().endswith("%"):
                continue

            # Avoid interpreting malformed OCR symbols
            # such as §.30 as a valid monetary amount.
            if re.search(
                r"[^\w\s][.,]\s*$",
                before
            ):

                continue

            amount = parse_amount(raw)

            if amount is None:
                continue

            candidates.append({

                "Line_Number": line_index + 1,

                "Source_Line": line,

                "Raw_Amount": raw,

                "Amount": amount,

                "Start_Position": match.start(),

                "End_Position": match.end()

            })

    return candidates


# ============================================================
# 3. CONTEXT RULES
# ============================================================

HARD_EXCLUSIONS = [

    r"\bsub[\s-]*total\b",

    r"\btotal\s+tax\b",

    r"\btax\s+total\b",

    r"\bgst\s+amount\b",

    r"\btax\s+amount\b",

    r"\bservice\s+charge\b",

    r"\bdiscount\b",

    r"\bchange\b",

    r"\bcash\s+(?:received|tender|paid)\b",

    r"\bamount\s+collected\b",

    r"\btotal\s+excluding\b",

    r"\btotal\s+exclusive\b",

    r"\btotal\s+excl\b",

    r"\bexcluding\s+gst\b",

    r"\bexclusive\s+of\s+gst\b",

    r"\bunit\s+price\b",

    r"\bquantity\b",

    r"\bqty\b",

    r"\bbalance\s+due\b",

    r"\btotal\s+discount\b",

    # V8.1: Exclude savings.
    r"\b(?:total\s+)?savings\b"

]


POSITIVE_RULES = [

    (
        r"\bgrand\s+total\b",
        14,
        "Grand total"
    ),

    (
        r"\bamount\s+payable\b",
        14,
        "Amount payable"
    ),

    (
        r"\bpayable\s+amount\b",
        14,
        "Payable amount"
    ),

    (
        r"\bnet(?:t)?\s+total\b",
        11,
        "Net/Nett total"
    ),

    (
        r"\btotal\s+amount\b",
        11,
        "Total amount"
    ),

    # OCR-tolerant adjusted-total recognition.
    (
        r"\b(?:total|lotal|fotal|tota1)\s+"
        r"(?:after|atter|af ter)\s+"
        r"(?:adj|ad j|adjust|adjustment)",
        16,
        "OCR-tolerant adjusted total"
    ),

    # Adjusted inclusive GST total.
    (
        r"\b(?:total|lotal|fotal)\s+"
        r"(?:after|atter)\s+"
        r"(?:adj|adjust|adjustment).*"
        r"(?:incl|inc|inclusive|gst)",
        19,
        "Adjusted inclusive total"
    ),

    (
        r"\btotal\s+sales\b",
        9,
        "Total sales"
    ),

    (
        r"\btotal\s+(?:incl|inclusive)\b",
        11,
        "Inclusive total"
    ),

    (
        r"\binclusive\s+of\s+gst\b",
        7,
        "Inclusive of GST"
    ),

    (
        r"\bamount\s+due\b",
        12,
        "Amount due"
    ),

    (
        r"\btotal\b",
        6,
        "Total keyword"
    ),

    # Common OCR errors in the word Total.
    (
        r"\b(?:lotal|fotal|tota1)\b",
        6,
        "OCR total keyword"
    )

]


NEGATIVE_RULES = [

    (
        r"\brounded\s+total\b",
        -3,
        "Rounded total caution"
    ),

    (
        r"\brounding\b",
        -3,
        "Rounding"
    ),

    (
        r"\bsubtotal\b",
        -8,
        "Subtotal variation"
    ),

    (
        r"\bsub\s+total\b",
        -8,
        "Sub total"
    ),

    (
        r"\btotal\s+incl",
        2,
        "Inclusive total"
    ),

    (
        r"\btotal\s+including\b",
        2,
        "Including total"
    ),

    (
        r"\bcash\b",
        -7,
        "Cash"
    ),

    (
        r"\btender\b",
        -7,
        "Tender"
    ),

    (
        r"\breceived\b",
        -5,
        "Received"
    ),

    (
        r"\bprice\b",
        -4,
        "Price"
    ),

    (
        r"\bamount\b",
        1,
        "Amount context"
    )

]


def get_nearby_context(lines, line_index):

    context = []

    start = max(0, line_index - 1)

    end = min(len(lines), line_index + 2)

    for index in range(start, end):

        if index == line_index:
            continue

        context.append(lines[index].lower())

    return context


# ============================================================
# 4. CANDIDATE SCORING
# ============================================================

def score_candidate(candidate, lines):

    line = candidate["Source_Line"].lower()

    line_index = candidate["Line_Number"] - 1

    score = 0

    reasons = []

    # Hard exclusions.
    for pattern in HARD_EXCLUSIONS:

        if re.search(pattern, line):

            reasons.append(
                "Hard exclusion: " + pattern
            )

            return -100, reasons, True

    def add(points, reason):

        nonlocal score

        score += points

        reasons.append(
            f"{reason}: {points:+d}"
        )

    # Positive context.
    for pattern, points, reason in POSITIVE_RULES:

        if re.search(pattern, line):

            add(points, reason)

    # Negative context.
    for pattern, points, reason in NEGATIVE_RULES:

        if re.search(pattern, line):

            add(points, reason)

    # Nearby context.
    nearby = get_nearby_context(
        lines,
        line_index
    )

    for nearby_line in nearby:

        if any(
            re.search(pattern, nearby_line)
            for pattern in HARD_EXCLUSIONS
        ):

            add(
                -4,
                "Nearby excluded context"
            )

        elif re.search(
            r"\b(grand\s+total|amount\s+payable|net(?:t)?\s+total)\b",
            nearby_line
        ):

            add(
                3,
                "Nearby strong total context"
            )

        elif re.search(
            r"\b(total|lotal|fotal|amount\s+due)\b",
            nearby_line
        ):

            add(
                1,
                "Nearby total context"
            )

    # Decimal format.
    if re.search(
        r"[.,]\s*\d{1,2}$",
        candidate["Raw_Amount"]
    ):

        add(
            2,
            "Decimal amount"
        )

    else:

        add(
            -2,
            "No decimal component"
        )

    # Large unformatted numbers.
    if candidate["Amount"] >= 10000:

        if not re.search(
            r"[.,]\s*\d{1,2}$",
            candidate["Raw_Amount"]
        ):

            add(
                -5,
                "Large unformatted amount"
            )

    return score, reasons, False


# ============================================================
# 5. V8.1 EXTRACTION WITH V6 FALLBACK
# ============================================================

def extract_total_v8_1(ocr_text, v6_prediction):

    fallback = normalize_number(
        v6_prediction
    )

    if not ocr_text.strip():

        return (
            fallback,
            "V6_Fallback_No_OCR",
            []
        )

    candidates = extract_candidates(
        ocr_text
    )

    if not candidates:

        return (
            fallback,
            "V6_Fallback_No_Candidates",
            []
        )

    lines = ocr_text.splitlines()

    ranked = []

    for candidate in candidates:

        score, reasons, rejected = score_candidate(
            candidate,
            lines
        )

        item = candidate.copy()

        item["Score"] = score

        item["Reasons"] = " | ".join(reasons)

        item["Hard_Rejected"] = rejected

        ranked.append(item)

    eligible = [

        item for item in ranked

        if not item["Hard_Rejected"]

    ]

    eligible.sort(
        key=lambda item: item["Score"],
        reverse=True
    )

    if not eligible:

        return (
            fallback,
            "V6_Fallback_All_Rejected",
            ranked
        )

    best = eligible[0]

    if best["Score"] < MIN_ACCEPT_SCORE:

        return (
            fallback,
            "V6_Fallback_Weak_Evidence",
            ranked
        )

    if len(eligible) >= 2:

        second = eligible[1]

        margin = (
            best["Score"] - second["Score"]
        )

        if margin < MIN_SCORE_MARGIN:

            return (
                fallback,
                "V6_Fallback_Ambiguous",
                ranked
            )

    return (
        best["Amount"],
        "V8_1_Selected",
        ranked
    )


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_model(data, prediction_column):

    valid = data[
        data["Total_Ground_Truth"].notna()
    ].copy()

    valid["GT"] = valid[
        "Total_Ground_Truth"
    ].apply(normalize_number)

    valid["Prediction"] = valid[
        prediction_column
    ].apply(normalize_number)

    valid = valid[
        valid["GT"].notna()
    ].copy()

    matches = (

        valid["Prediction"].notna()

        & (

            valid["Prediction"].round(2)

            == valid["GT"].round(2)

        )

    )

    exact_matches = int(
        matches.sum()
    )

    valid_gt = len(valid)

    predictions = int(
        valid["Prediction"].notna().sum()
    )

    precision = (

        exact_matches / predictions

        if predictions else 0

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

        "Model": prediction_column,

        "Valid_GT": valid_gt,

        "Predictions": predictions,

        "Exact_Matches": exact_matches,

        "Exact_Match_Rate_Percent": round(
            exact_matches / valid_gt * 100,
            2
        ) if valid_gt else 0,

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
        )

    }


# ============================================================
# 7. TRANSITION ANALYSIS
# ============================================================

def transition_label(row):

    if row["V6_Correct"] and row["V8_1_Correct"]:

        return "Correct in both"

    if not row["V6_Correct"] and not row["V8_1_Correct"]:

        return "Incorrect in both"

    if row["V6_Correct"]:

        return "V6 only correct"

    return "V8.1 only correct"


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "RULE-BASED ENTITY EXTRACTION - VERSION 8.1"
    )

    print("=" * 75)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading V3 OCR comparison data...")

    v3 = pd.read_csv(V3_FILE)

    print("V3 records:", len(v3))

    print("\nLoading V6 hybrid comparison data...")

    v6 = pd.read_csv(V6_FILE)

    print("V6 records:", len(v6))

    # Actual V3 columns.
    required_v3 = [

        "Receipt_ID",

        "OCR_Text",

        "Total_Normalized"

    ]

    # Actual V6 columns.
    required_v6 = [

        "Receipt_ID",

        "Company_Predicted",

        "Address_Predicted",

        "Date_Predicted",

        "Total_Predicted",

        "Company_Ground_Truth",

        "Address_Ground_Truth",

        "Date_Ground_Truth",

        "Total_Ground_Truth"

    ]

    for column in required_v3:

        if column not in v3.columns:

            raise ValueError(
                f"Missing V3 column: {column}"
            )

    for column in required_v6:

        if column not in v6.columns:

            raise ValueError(
                f"Missing V6 column: {column}"
            )

    v3_data = v3[
        required_v3
    ].copy()

    v6_data = v6[
        required_v6
    ].copy()

    if v3_data["Receipt_ID"].duplicated().any():

        raise ValueError(
            "Duplicate Receipt_ID found in V3."
        )

    if v6_data["Receipt_ID"].duplicated().any():

        raise ValueError(
            "Duplicate Receipt_ID found in V6."
        )

    # --------------------------------------------------------
    # Merge
    # --------------------------------------------------------

    data = v3_data.merge(

        v6_data,

        on="Receipt_ID",

        how="inner",

        validate="one_to_one"

    )

    if (
        len(data) != len(v3_data)
        or len(data) != len(v6_data)
    ):

        raise ValueError(
            "V3 and V6 records did not match completely."
        )

    print("\nMatched records:", len(data))

    # --------------------------------------------------------
    # Ground truth consistency check
    # --------------------------------------------------------

    gt_v3 = data[
        "Total_Normalized"
    ].apply(normalize_number)

    gt_v6 = data[
        "Total_Ground_Truth"
    ].apply(normalize_number)

    if not gt_v3.equals(gt_v6):

        raise ValueError(
            "V3 and V6 total ground-truth values do not match."
        )

    # --------------------------------------------------------
    # Preserve V6 predictions
    # --------------------------------------------------------

    data["Total_Predicted"] = data[
        "Total_Predicted"
    ].apply(normalize_number)

    data["OCR_Text"] = data[
        "OCR_Text"
    ].apply(safe_text)

    # --------------------------------------------------------
    # Run V8.1
    # --------------------------------------------------------

    print("\nRunning V8.1 total extraction...")

    predictions = []

    decisions = []

    candidate_records = []

    for _, row in data.iterrows():

        prediction, decision, candidates = extract_total_v8_1(

            row["OCR_Text"],

            row["Total_Predicted"]

        )

        predictions.append(prediction)

        decisions.append(decision)

        for candidate in candidates:

            candidate_records.append({

                "Receipt_ID": row["Receipt_ID"],

                **candidate

            })

    data["Total_V8_1_Predicted"] = predictions

    data["V8_1_Decision"] = decisions

    print(
        "Processed receipts:",
        len(data)
    )

    # --------------------------------------------------------
    # Evaluation metrics
    # --------------------------------------------------------

    metrics = pd.DataFrame([

        evaluate_model(
            data,
            "Total_Predicted"
        ),

        evaluate_model(
            data,
            "Total_V8_1_Predicted"
        )

    ])

    # --------------------------------------------------------
    # Transition analysis
    # --------------------------------------------------------

    transition_data = data[

        [

            "Receipt_ID",

            "Total_Ground_Truth",

            "Total_Predicted",

            "Total_V8_1_Predicted"

        ]

    ].copy()

    transition_data["GT"] = transition_data[
        "Total_Ground_Truth"
    ].apply(normalize_number)

    transition_data["V6"] = transition_data[
        "Total_Predicted"
    ].apply(normalize_number)

    transition_data["V8_1"] = transition_data[
        "Total_V8_1_Predicted"
    ].apply(normalize_number)

    transition_data["V6_Correct"] = (

        transition_data["V6"].notna()

        & (

            transition_data["V6"]

            == transition_data["GT"]

        )

    )

    transition_data["V8_1_Correct"] = (

        transition_data["V8_1"].notna()

        & (

            transition_data["V8_1"]

            == transition_data["GT"]

        )

    )

    transition_data["Transition"] = transition_data.apply(

        transition_label,

        axis=1

    )

    transitions = (

        transition_data

        .groupby("Transition")

        .size()

        .reset_index(name="Count")

    )

    # --------------------------------------------------------
    # Error analysis
    # --------------------------------------------------------

    errors = data[
        data["Total_Ground_Truth"].notna()
    ].copy()

    errors["GT"] = errors[
        "Total_Ground_Truth"
    ].apply(normalize_number)

    errors["Prediction"] = errors[
        "Total_V8_1_Predicted"
    ].apply(normalize_number)

    errors = errors[

        errors["Prediction"].isna()

        | (

            errors["Prediction"]

            != errors["GT"]

        )

    ].copy()

    errors = errors[

        [

            "Receipt_ID",

            "GT",

            "Prediction",

            "V8_1_Decision",

            "OCR_Text"

        ]

    ]

    # --------------------------------------------------------
    # Candidate analysis
    # --------------------------------------------------------

    candidate_df = pd.DataFrame(
        candidate_records
    )

    if not candidate_df.empty:

        candidate_df = candidate_df.sort_values(

            ["Receipt_ID", "Score"],

            ascending=[True, False]

        )

        candidate_df["Candidate_Rank"] = (

            candidate_df.groupby(
                "Receipt_ID"
            ).cumcount() + 1

        )

    # --------------------------------------------------------
    # Fallback analysis
    # --------------------------------------------------------

    fallback_analysis = (

        data.groupby("V8_1_Decision")

        .size()

        .reset_index(name="Count")

        .sort_values(
            "Count",
            ascending=False
        )

    )

    # --------------------------------------------------------
    # Save output files
    # --------------------------------------------------------

    data.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "training_total_comparison_v8_1.csv"
        ),

        index=False

    )

    metrics.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "total_evaluation_metrics_v8_1.csv"
        ),

        index=False

    )

    transitions.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "total_v6_v8_1_transitions.csv"
        ),

        index=False

    )

    errors.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "total_extraction_errors_v8_1.csv"
        ),

        index=False

    )

    candidate_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "total_candidate_analysis_v8_1.csv"
        ),

        index=False

    )

    fallback_analysis.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "v8_1_fallback_analysis.csv"
        ),

        index=False

    )

    # --------------------------------------------------------
    # Summary report
    # --------------------------------------------------------

    summary_file = os.path.join(
        OUTPUT_DIR,
        "v8_1_summary.txt"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("=" * 70 + "\n")

        file.write(
            "RULE-BASED ENTITY EXTRACTION - VERSION 8.1\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(
            f"Total training receipts: {len(data)}\n"
        )

        file.write(
            "Valid total ground truth: "
            f"{data['Total_Ground_Truth'].notna().sum()}\n\n"
        )

        file.write(
            "EVALUATION METRICS\n"
        )

        file.write("-" * 70 + "\n")

        file.write(
            metrics.to_string(index=False)
        )

        file.write("\n\nTRANSITION ANALYSIS\n")

        file.write("-" * 70 + "\n")

        file.write(
            transitions.to_string(index=False)
        )

        file.write("\n\nDECISION ANALYSIS\n")

        file.write("-" * 70 + "\n")

        file.write(
            fallback_analysis.to_string(index=False)
        )

        file.write("\n")

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("V6 vs V8.1 EVALUATION")

    print("=" * 75)

    print(
        metrics.to_string(index=False)
    )

    print("\nTRANSITION ANALYSIS")

    print("-" * 75)

    print(
        transitions.to_string(index=False)
    )

    print("\nV8.1 DECISION ANALYSIS")

    print("-" * 75)

    print(
        fallback_analysis.to_string(index=False)
    )

    print(
        "\nV8.1 total extraction errors:",
        len(errors)
    )

    print("\nAll files saved to:")

    print(OUTPUT_DIR)

    print("\nV8.1 completed successfully.")


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
