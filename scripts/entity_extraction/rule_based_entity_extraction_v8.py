
import os
import re
import pandas as pd
import numpy as np

# ============================================================
# RULE-BASED ENTITY EXTRACTION - VERSION 8
#
# Company : V6
# Address : V6
# Date    : V6
# Total   : V8 Context-Aware Extraction + V6 Fallback
#
# Predictions use OCR text and V6 predictions only.
# Ground truth is used ONLY for evaluation.
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

V3_FILE = os.path.join(
    BASE_DIR, "Output", "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V3",
    "training_entity_comparison_v3.csv"
)

V6_FILE = os.path.join(
    BASE_DIR, "Output", "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V6",
    "training_entity_comparison_v6.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Output", "NLP_Entity_Extraction",
    "Rule_Based_Baseline_V8"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# A candidate must reach this score to replace V6.
MIN_ACCEPT_SCORE = 7

# When two candidates are close, prefer the V6 fallback.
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
        number = float(str(value).replace(",", "").strip())

        if not np.isfinite(number):
            return None

        return round(number, 2)

    except (ValueError, TypeError):
        return None


def parse_amount(raw):
    """
    Convert OCR monetary strings into numeric values.

    Examples:
        39.80
        39. 80
        39,80
        1,250.00
        33,92
    """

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

        matches = list(AMOUNT_PATTERN.finditer(line))

        for match in matches:

            raw = match.group(0)

            amount = parse_amount(raw)

            if amount is None:
                continue

            # Reject percentages such as 6% GST.
            after = line[match.end():].lstrip()

            before = line[:match.start()].rstrip()

            if after.startswith("%"):
                continue

            if before.endswith("%"):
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

    r"\btotal\s+discount\b"

]


POSITIVE_RULES = [

    (r"\bgrand\s+total\b", 14, "Grand total"),

    (r"\bamount\s+payable\b", 14, "Amount payable"),

    (r"\bpayable\s+amount\b", 14, "Payable amount"),

    (r"\bnet(?:t)?\s+total\b", 11, "Net/Nett total"),

    (r"\btotal\s+amount\b", 11, "Total amount"),

    (r"\btotal\s+after\s+adj", 11, "Total after adjustment"),

    (r"\btotal\s+sales\b", 9, "Total sales"),

    (r"\btotal\s+(?:incl|inclusive)\b", 11, "Inclusive total"),

    (r"\binclusive\s+of\s+gst\b", 7, "Inclusive of GST"),

    (r"\bamount\s+due\b", 12, "Amount due"),

    (r"\btotal\b", 6, "Total keyword")

]


NEGATIVE_RULES = [

    (r"\brounded\s+total\b", -3, "Rounded total caution"),

    (r"\brounding\b", -3, "Rounding"),

    (r"\bsubtotal\b", -8, "Subtotal variation"),

    (r"\bsub\s+total\b", -8, "Sub total"),

    (r"\btotal\s+incl", 2, "Inclusive total"),

    (r"\btotal\s+including\b", 2, "Including total"),

    (r"\bcash\b", -7, "Cash"),

    (r"\btender\b", -7, "Tender"),

    (r"\breceived\b", -5, "Received"),

    (r"\bprice\b", -4, "Price"),

    (r"\bamount\b", 1, "Amount context")

]


def get_nearby_context(lines, line_index):

    context = []

    for index in range(
        max(0, line_index - 1),
        min(len(lines), line_index + 2)
    ):

        if index == line_index:
            continue

        context.append(lines[index].lower())

    return context


def score_candidate(candidate, lines):

    line = candidate["Source_Line"].lower()

    line_index = candidate["Line_Number"] - 1

    score = 0

    reasons = []

    hard_rejected = False

    def add(points, reason):

        nonlocal score

        score += points

        reasons.append(f"{reason}: {points:+d}")

    # --------------------------------------------------------
    # HARD EXCLUSIONS
    # --------------------------------------------------------

    for pattern in HARD_EXCLUSIONS:

        if re.search(pattern, line):

            hard_rejected = True

            reasons.append(
                "Hard exclusion: " + pattern
            )

            break

    if hard_rejected:

        return -100, reasons, True

    # --------------------------------------------------------
    # POSITIVE LINE CONTEXT
    # --------------------------------------------------------

    for pattern, points, reason in POSITIVE_RULES:

        if re.search(pattern, line):

            add(points, reason)

    # --------------------------------------------------------
    # NEGATIVE LINE CONTEXT
    # --------------------------------------------------------

    for pattern, points, reason in NEGATIVE_RULES:

        if re.search(pattern, line):

            add(points, reason)

    # --------------------------------------------------------
    # NEARBY CONTEXT
    # --------------------------------------------------------

    nearby = get_nearby_context(lines, line_index)

    for nearby_line in nearby:

        if any(
            re.search(pattern, nearby_line)
            for pattern in HARD_EXCLUSIONS
        ):

            add(-4, "Nearby excluded context")

        elif re.search(
            r"\b(grand\s+total|amount\s+payable|net(?:t)?\s+total)\b",
            nearby_line
        ):

            add(3, "Nearby strong total context")

        elif re.search(
            r"\b(total|amount\s+due)\b",
            nearby_line
        ):

            add(1, "Nearby total context")

    # --------------------------------------------------------
    # AMOUNT FORMAT
    # --------------------------------------------------------

    if re.search(
        r"[.,]\s*\d{1,2}$",
        candidate["Raw_Amount"]
    ):

        add(2, "Decimal amount")

    else:

        add(-2, "No decimal component")

    if candidate["Amount"] >= 10000:

        if not re.search(
            r"[.,]\s*\d{1,2}$",
            candidate["Raw_Amount"]
        ):

            add(-5, "Large unformatted amount")

    return score, reasons, False


# ============================================================
# 4. V8 EXTRACTION WITH V6 FALLBACK
# ============================================================

def extract_total_v8(ocr_text, v6_prediction):

    fallback = normalize_number(v6_prediction)

    if not ocr_text.strip():

        return {

            "Prediction": fallback,

            "Source": "V6_Fallback_No_OCR",

            "Selected_Line": "",

            "Selected_Raw_Amount": "",

            "Selected_Score": None,

            "Candidate_Trace": "No OCR text",

            "Candidates": []

        }

    lines = ocr_text.splitlines()

    candidates = extract_candidates(ocr_text)

    if not candidates:

        return {

            "Prediction": fallback,

            "Source": "V6_Fallback_No_Candidates",

            "Selected_Line": "",

            "Selected_Raw_Amount": "",

            "Selected_Score": None,

            "Candidate_Trace": "No monetary candidates",

            "Candidates": []

        }

    scored = []

    for candidate in candidates:

        score, reasons, rejected = score_candidate(
            candidate,
            lines
        )

        item = candidate.copy()

        item["Score"] = score

        item["Rejected"] = rejected

        item["Score_Reasons"] = "; ".join(reasons)

        scored.append(item)

    eligible = [

        item for item in scored

        if not item["Rejected"]

    ]

    eligible.sort(

        key=lambda item: (

            item["Score"],

            -item["Line_Number"],

            -item["Start_Position"]

        ),

        reverse=True

    )

    trace_items = sorted(

        scored,

        key=lambda item: item["Score"],

        reverse=True

    )[:5]

    trace = " | ".join(

        f"{item['Amount']:.2f}"
        f" [score={item['Score']}]"
        f" line={item['Line_Number']}"
        f" rejected={item['Rejected']}"

        for item in trace_items

    )

    if not eligible:

        return {

            "Prediction": fallback,

            "Source": "V6_Fallback_All_Rejected",

            "Selected_Line": "",

            "Selected_Raw_Amount": "",

            "Selected_Score": None,

            "Candidate_Trace": trace,

            "Candidates": scored

        }

    best = eligible[0]

    second_score = (

        eligible[1]["Score"]

        if len(eligible) > 1

        else -100

    )

    margin = best["Score"] - second_score

    # --------------------------------------------------------
    # DECISION: USE V8 OR RETAIN V6
    # --------------------------------------------------------

    if best["Score"] < MIN_ACCEPT_SCORE:

        return {

            "Prediction": fallback,

            "Source": "V6_Fallback_Weak_Evidence",

            "Selected_Line": best["Source_Line"],

            "Selected_Raw_Amount": best["Raw_Amount"],

            "Selected_Score": best["Score"],

            "Candidate_Trace": trace,

            "Candidates": scored

        }

    if margin < MIN_SCORE_MARGIN:

        return {

            "Prediction": fallback,

            "Source": "V6_Fallback_Ambiguous",

            "Selected_Line": best["Source_Line"],

            "Selected_Raw_Amount": best["Raw_Amount"],

            "Selected_Score": best["Score"],

            "Candidate_Trace": trace,

            "Candidates": scored

        }

    return {

        "Prediction": best["Amount"],

        "Source": "V8_Selected",

        "Selected_Line": best["Source_Line"],

        "Selected_Raw_Amount": best["Raw_Amount"],

        "Selected_Score": best["Score"],

        "Candidate_Trace": trace,

        "Candidates": scored

    }


# ============================================================
# 5. LOAD V3 AND V6 DATA
# ============================================================

print("=" * 75)

print("RULE-BASED ENTITY EXTRACTION - VERSION 8")

print("CONTEXT-AWARE TOTAL EXTRACTION WITH V6 FALLBACK")

print("=" * 75)

print("\nLoading V3 OCR comparison data...")

v3 = pd.read_csv(V3_FILE)

print("V3 records:", len(v3))


print("\nLoading V6 hybrid comparison data...")

v6 = pd.read_csv(V6_FILE)

print("V6 records:", len(v6))


required_v3 = [

    "Receipt_ID",

    "OCR_Text"

]

required_v6 = [

    "Receipt_ID",

    "Company_Ground_Truth",

    "Company_Predicted",

    "Address_Ground_Truth",

    "Address_Predicted",

    "Date_Ground_Truth",

    "Date_Predicted",

    "Total_Ground_Truth",

    "Total_Predicted"

]


for col in required_v3:

    if col not in v3.columns:

        raise KeyError(
            f"Missing V3 column: {col}"
        )


for col in required_v6:

    if col not in v6.columns:

        raise KeyError(
            f"Missing V6 column: {col}"
        )


if v3["Receipt_ID"].duplicated().any():

    raise ValueError("Duplicate IDs in V3 data.")


if v6["Receipt_ID"].duplicated().any():

    raise ValueError("Duplicate IDs in V6 data.")


# ============================================================
# 6. MERGE AND VALIDATE
# ============================================================

ocr_data = v3[

    ["Receipt_ID", "OCR_Text"]

].copy()


data = v6.merge(

    ocr_data,

    on="Receipt_ID",

    how="left",

    validate="one_to_one"

)


print("\nMERGE CHECK")

print("-" * 75)

print("V3 records:", len(v3))

print("V6 records:", len(v6))

print("Merged records:", len(data))

missing_ocr = data["OCR_Text"].isna()

print("Missing OCR text:", missing_ocr.sum())


if len(data) != 626:

    raise ValueError(
        "Expected 626 merged training receipts."
    )


if missing_ocr.any():

    print("\nReceipts with missing OCR text:")

    print(

        data.loc[
            missing_ocr,
            "Receipt_ID"
        ].to_string(index=False)

    )

    data["OCR_Text"] = data["OCR_Text"].fillna("")


print("\nEmpty OCR records will be retained.")


# ============================================================
# 7. GENERATE V8 PREDICTIONS
# ============================================================

print("\nGenerating V8 total predictions...")

results = []

candidate_rows = []

for index, row in data.iterrows():

    result = extract_total_v8(

        safe_text(row["OCR_Text"]),

        row["Total_Predicted"]

    )

    results.append(result)

    for candidate in result["Candidates"]:

        candidate_rows.append({

            "Receipt_ID": row["Receipt_ID"],

            **candidate

        })

    if (index + 1) % 100 == 0:

        print(
            f"Processed {index + 1}/{len(data)} receipts"
        )


data["Total_V8_Predicted"] = [

    item["Prediction"] for item in results

]

data["Total_V8_Source"] = [

    item["Source"] for item in results

]

data["Total_V8_Source_Line"] = [

    item["Selected_Line"] for item in results

]

data["Total_V8_Raw_Amount"] = [

    item["Selected_Raw_Amount"] for item in results

]

data["Total_V8_Score"] = [

    item["Selected_Score"] for item in results

]

data["Total_V8_Candidate_Trace"] = [

    item["Candidate_Trace"] for item in results

]


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate_model(df, prediction_column):

    valid = df[

        df["Total_Ground_Truth"].notna()

    ].copy()

    valid["GT_Number"] = valid[

        "Total_Ground_Truth"

    ].apply(normalize_number)

    valid["Pred_Number"] = valid[

        prediction_column

    ].apply(normalize_number)

    valid = valid[

        valid["GT_Number"].notna()

    ].copy()

    valid["Has_Prediction"] = (

        valid["Pred_Number"].notna()

    )

    valid["Correct"] = (

        valid["Has_Prediction"]

        & np.isclose(

            valid["GT_Number"].fillna(0),

            valid["Pred_Number"].fillna(0),

            atol=0.001

        )

    )

    valid_gt = len(valid)

    predicted = int(

        valid["Has_Prediction"].sum()

    )

    exact = int(

        valid["Correct"].sum()

    )

    precision = (

        exact / predicted

        if predicted else 0

    )

    recall = (

        exact / valid_gt

        if valid_gt else 0

    )

    f1 = (

        2 * precision * recall / (precision + recall)

        if precision + recall else 0

    )

    return {

        "Model": prediction_column,

        "Valid_Ground_Truth": valid_gt,

        "Predictions_Non_Empty": predicted,

        "Exact_Matches": exact,

        "Exact_Match_Rate_Percent": round(

            exact / valid_gt * 100,

            2

        ) if valid_gt else 0,

        "Precision": round(precision, 4),

        "Recall": round(recall, 4),

        "F1_Score": round(f1, 4)

    }


metrics = pd.DataFrame([

    evaluate_model(data, "Total_Predicted"),

    evaluate_model(data, "Total_V7_Predicted")
    if "Total_V7_Predicted" in data.columns
    else evaluate_model(data, "Total_V8_Predicted"),

    evaluate_model(data, "Total_V8_Predicted")

])

# Keep only the two relevant comparison rows.
metrics = metrics[

    metrics["Model"].isin([

        "Total_Predicted",

        "Total_V8_Predicted"

    ])

].copy()


# ============================================================
# 9. ERROR ANALYSIS
# ============================================================

errors = []

for _, row in data.iterrows():

    gt = normalize_number(row["Total_Ground_Truth"])

    pred = normalize_number(row["Total_V8_Predicted"])

    if gt is None:
        continue

    correct = (

        pred is not None

        and np.isclose(gt, pred, atol=0.001)

    )

    if not correct:

        errors.append({

            "Receipt_ID": row["Receipt_ID"],

            "Ground_Truth": row["Total_Ground_Truth"],

            "V6_Prediction": row["Total_Predicted"],

            "V8_Prediction": row["Total_V8_Predicted"],

            "Absolute_Error": (

                abs(gt - pred)

                if pred is not None else None

            ),

            "V8_Source": row["Total_V8_Source"],

            "V8_Source_Line": row["Total_V8_Source_Line"],

            "V8_Score": row["Total_V8_Score"],

            "Candidate_Trace": row[
                "Total_V8_Candidate_Trace"
            ]

        })


errors_df = pd.DataFrame(errors)


# ============================================================
# 10. V6 VS V8 TRANSITION ANALYSIS
# ============================================================

transitions = []

for _, row in data.iterrows():

    gt = normalize_number(row["Total_Ground_Truth"])

    if gt is None:
        continue

    v6_pred = normalize_number(row["Total_Predicted"])

    v8_pred = normalize_number(row["Total_V8_Predicted"])

    v6_correct = (

        v6_pred is not None

        and np.isclose(gt, v6_pred, atol=0.001)

    )

    v8_correct = (

        v8_pred is not None

        and np.isclose(gt, v8_pred, atol=0.001)

    )

    if v6_correct and v8_correct:

        transition = "Correct in both"

    elif v6_correct and not v8_correct:

        transition = "V6 only correct"

    elif not v6_correct and v8_correct:

        transition = "V8 only correct"

    else:

        transition = "Incorrect in both"

    transitions.append({

        "Receipt_ID": row["Receipt_ID"],

        "Ground_Truth": row["Total_Ground_Truth"],

        "V6_Prediction": row["Total_Predicted"],

        "V8_Prediction": row["Total_V8_Predicted"],

        "V8_Source": row["Total_V8_Source"],

        "Transition": transition

    })


transitions_df = pd.DataFrame(transitions)


# ============================================================
# 11. FALLBACK ANALYSIS
# ============================================================

fallback_summary = (

    data["Total_V8_Source"]

    .value_counts()

    .rename_axis("Decision")

    .reset_index(name="Receipt_Count")

)


# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

comparison_file = os.path.join(
    OUTPUT_DIR,
    "training_total_comparison_v8.csv"
)

metrics_file = os.path.join(
    OUTPUT_DIR,
    "total_evaluation_metrics_v8.csv"
)

errors_file = os.path.join(
    OUTPUT_DIR,
    "total_extraction_errors_v8.csv"
)

transitions_file = os.path.join(
    OUTPUT_DIR,
    "total_v6_v8_transitions.csv"
)

candidates_file = os.path.join(
    OUTPUT_DIR,
    "total_candidate_analysis_v8.csv"
)

fallback_file = os.path.join(
    OUTPUT_DIR,
    "v8_fallback_analysis.csv"
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "v8_summary.txt"
)


comparison_columns = [

    "Receipt_ID",

    "Company_Ground_Truth",

    "Company_Predicted",

    "Address_Ground_Truth",

    "Address_Predicted",

    "Date_Ground_Truth",

    "Date_Predicted",

    "Total_Ground_Truth",

    "Total_Predicted",

    "Total_V8_Predicted",

    "Total_V8_Source",

    "Total_V8_Source_Line",

    "Total_V8_Raw_Amount",

    "Total_V8_Score",

    "Total_V8_Candidate_Trace"

]


data[comparison_columns].to_csv(

    comparison_file,

    index=False

)


metrics.to_csv(

    metrics_file,

    index=False

)


errors_df.to_csv(

    errors_file,

    index=False

)


transitions_df.to_csv(

    transitions_file,

    index=False

)


pd.DataFrame(candidate_rows).to_csv(

    candidates_file,

    index=False

)


fallback_summary.to_csv(

    fallback_file,

    index=False

)


# ============================================================
# 13. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)

print("V6 VS V8 TOTAL EXTRACTION RESULTS")

print("=" * 75)

print(metrics.to_string(index=False))


print("\nV6 VS V8 TRANSITIONS")

print("-" * 75)

print(

    transitions_df["Transition"]

    .value_counts()

    .to_string()

)


print("\nV8 DECISION BREAKDOWN")

print("-" * 75)

print(fallback_summary.to_string(index=False))


print("\nV8 TOTAL ERRORS:", len(errors_df))


print("\nOUTPUT FILES")

print("-" * 75)

print("Comparison :", comparison_file)

print("Metrics    :", metrics_file)

print("Errors     :", errors_file)

print("Transitions:", transitions_file)

print("Candidates :", candidates_file)

print("Fallback   :", fallback_file)


# ============================================================
# 14. SAVE SUMMARY
# ============================================================

with open(

    summary_file,

    "w",

    encoding="utf-8"

) as file:

    file.write(
        "RULE-BASED ENTITY EXTRACTION - VERSION 8\n"
    )

    file.write(
        "CONTEXT-AWARE TOTAL EXTRACTION WITH V6 FALLBACK\n"
    )

    file.write("=" * 75 + "\n\n")

    file.write("Prediction sources:\n")

    file.write("Company : V6\n")

    file.write("Address : V6\n")

    file.write("Date    : V6\n")

    file.write("Total   : V8 with V6 fallback\n\n")

    file.write("Evaluation metrics:\n")

    file.write(metrics.to_string(index=False))

    file.write("\n\nTransition analysis:\n")

    file.write(

        transitions_df["Transition"]

        .value_counts()

        .to_string()

    )

    file.write("\n\nDecision breakdown:\n")

    file.write(fallback_summary.to_string(index=False))

    file.write(
        f"\n\nV8 total errors: {len(errors_df)}\n"
    )

    file.write(
        "\nV8 predictions use OCR text and V6 predictions only.\n"
    )

    file.write(
        "Ground-truth totals are used exclusively for evaluation.\n"
    )


print("\nSummary saved:", summary_file)

print("\nV8 TOTAL EXTRACTION COMPLETED!")

print("=" * 75)
