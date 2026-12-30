
import os
import re
import pandas as pd
import numpy as np

# ============================================================
# V7 - ADVANCED TOTAL ENTITY EXTRACTION
#
# Company : V6
# Address : V6
# Date    : V6
# Total   : V7 Candidate Ranking
#
# OCR text is used to generate predictions.
# Ground truth is used ONLY for evaluation.
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    "Rule_Based_Baseline_V7"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. TEXT AND NUMERIC NORMALIZATION
# ============================================================

def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value)


def normalize_total(value):

    if pd.isna(value):
        return None

    try:
        return round(
            float(str(value).replace(",", "").strip()),
            2
        )

    except (ValueError, TypeError):
        return None


def parse_amount(raw):

    """
    Parse monetary values from OCR text.

    Examples:
        39.80
        39. 80
        39,80
        1,250.00
        33,92
    """

    value = str(raw).strip()

    value = re.sub(r"\s+", "", value)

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
# 2. MONETARY CANDIDATE EXTRACTION
# ============================================================

AMOUNT_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\s*[.,]\s*\d{1,2})?"
    r"(?!\d)"
)


def extract_candidates(ocr_text):

    lines = ocr_text.splitlines()

    candidates = []

    for line_number, line in enumerate(lines, start=1):

        line = line.strip()

        if not line:
            continue

        lower = line.lower()

        # Ignore obvious date lines.
        if re.search(
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            lower
        ):
            continue

        # Ignore obvious time lines.
        if re.search(
            r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
            lower
        ):
            continue

        matches = list(
            AMOUNT_PATTERN.finditer(line)
        )

        for match in matches:

            raw_amount = match.group(0)

            amount = parse_amount(raw_amount)

            if amount is None:
                continue

            candidates.append({

                "Line_Number": line_number,

                "Source_Line": line,

                "Raw_Amount": raw_amount,

                "Amount": amount

            })

    return candidates


# ============================================================
# 3. CANDIDATE SCORING
# ============================================================

def score_candidate(candidate):

    lower = candidate["Source_Line"].lower()

    raw = candidate["Raw_Amount"]

    score = 0

    reasons = []

    def add(points, reason):

        nonlocal score

        score += points

        reasons.append(
            f"{reason}: {points:+d}"
        )

    # --------------------------------------------------------
    # POSITIVE TOTAL INDICATORS
    # --------------------------------------------------------

    if "grand total" in lower:
        add(12, "Grand total")

    if "amount payable" in lower:
        add(12, "Amount payable")

    if "payable amount" in lower:
        add(12, "Payable amount")

    if "total amount" in lower:
        add(10, "Total amount")

    if "net total" in lower or "nett total" in lower:
        add(9, "Net total")

    if "total sales" in lower:
        add(8, "Total sales")

    if "total after adj" in lower:
        add(9, "Total after adjustment")

    if "total incl" in lower or "total inclusive" in lower:
        add(9, "Inclusive total")

    if "inclusive of gst" in lower:
        add(5, "GST inclusive")

    if re.search(r"\btotal\b", lower):
        add(7, "Total keyword")

    # Rounded total is not automatically the payable total.
    if "rounded total" in lower or "round total" in lower:
        add(-3, "Rounded total caution")

    # --------------------------------------------------------
    # NEGATIVE INDICATORS
    # --------------------------------------------------------

    negative_rules = [

        ("sub-total", -10, "Subtotal"),
        ("subtotal", -10, "Subtotal"),

        ("total excl", -11, "Exclusive total"),
        ("total excluding", -11, "Exclusive total"),

        ("excluding gst", -8, "GST exclusive"),

        ("gst amount", -7, "GST amount"),
        ("tax amount", -7, "Tax amount"),

        ("service charge", -8, "Service charge"),

        ("cash", -9, "Cash"),
        ("change", -12, "Change"),
        ("tender", -9, "Tender"),

        ("received", -7, "Received amount"),

        ("balance", -6, "Balance"),

        ("discount", -7, "Discount"),

        ("unit price", -9, "Unit price"),

        ("qty", -5, "Quantity"),
        ("quantity", -5, "Quantity"),

        ("price", -5, "Price"),

        ("amount collected", -5, "Collected amount")

    ]

    for keyword, points, reason in negative_rules:

        if keyword in lower:

            add(points, reason)

    # --------------------------------------------------------
    # NUMERIC FORMAT
    # --------------------------------------------------------

    if re.search(r"[.,]\s*\d{1,2}$", raw):

        add(2, "Decimal amount")

    else:

        add(-2, "No decimal component")

    # Penalize suspiciously large integers.
    if candidate["Amount"] >= 10000:

        if not re.search(
            r"[.,]\s*\d{1,2}$",
            raw
        ):

            add(-5, "Large integer amount")

    return score, reasons


# ============================================================
# 4. V7 TOTAL EXTRACTION
# ============================================================

def extract_total_v7(ocr_text):

    if not ocr_text.strip():

        return (
            None,
            "",
            "",
            "No OCR text",
            []
        )

    candidates = extract_candidates(ocr_text)

    if not candidates:

        return (
            None,
            "",
            "",
            "No monetary candidates",
            []
        )

    scored = []

    for candidate in candidates:

        score, reasons = score_candidate(candidate)

        item = candidate.copy()

        item["Score"] = score

        item["Score_Reasons"] = "; ".join(reasons)

        scored.append(item)

    # Highest score wins.
    # Earlier line wins when scores are tied.
    scored.sort(
        key=lambda item: (
            item["Score"],
            -item["Line_Number"]
        ),
        reverse=True
    )

    best = scored[0]

    trace = " | ".join([

        (
            f"{item['Amount']:.2f}"
            f" [score={item['Score']}]"
            f" line={item['Line_Number']}"
        )

        for item in scored[:5]

    ])

    return (

        best["Amount"],

        best["Source_Line"],

        best["Raw_Amount"],

        trace,

        scored

    )


# ============================================================
# 5. LOAD DATA
# ============================================================

print("=" * 75)

print("RULE-BASED ENTITY EXTRACTION - VERSION 7")

print("ADVANCED TOTAL CANDIDATE RANKING")

print("=" * 75)


print("\nLoading V3 OCR comparison data...")

v3 = pd.read_csv(V3_FILE)

print("V3 records:", len(v3))


print("\nLoading V6 hybrid predictions...")

v6 = pd.read_csv(V6_FILE)

print("V6 records:", len(v6))


required_v3 = [

    "Receipt_ID",

    "OCR_Text",

    "Total_Normalized"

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

    raise ValueError(
        "Duplicate receipt IDs in V3."
    )


if v6["Receipt_ID"].duplicated().any():

    raise ValueError(
        "Duplicate receipt IDs in V6."
    )


# ============================================================
# 6. MERGE DATA - FIXED EMPTY OCR HANDLING
# ============================================================

ocr_data = v3[

    [

        "Receipt_ID",

        "OCR_Text",

        "Total_Normalized"

    ]

].copy()


baseline = v6.copy()


data = baseline.merge(

    ocr_data,

    on="Receipt_ID",

    how="left",

    validate="one_to_one"

)


print("\nMERGE CHECK")

print("-" * 75)

print("V6 records:", len(v6))

print("V3 records:", len(v3))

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

    # Retain these receipts.
    # They will produce no prediction.

    data["OCR_Text"] = data["OCR_Text"].fillna("")


print("\nMissing OCR records will be retained.")


# ============================================================
# 7. GENERATE V7 PREDICTIONS
# ============================================================

print("\nGenerating V7 total predictions...")

total_predictions = []

source_lines = []

raw_amounts = []

candidate_traces = []

all_candidate_rows = []


for index, row in data.iterrows():

    receipt_id = row["Receipt_ID"]

    ocr_text = safe_text(row["OCR_Text"])


    prediction, source_line, raw_amount, trace, candidates = (

        extract_total_v7(ocr_text)

    )


    total_predictions.append(prediction)

    source_lines.append(source_line)

    raw_amounts.append(raw_amount)

    candidate_traces.append(trace)


    for candidate in candidates:

        all_candidate_rows.append({

            "Receipt_ID": receipt_id,

            **candidate

        })


    if (index + 1) % 100 == 0:

        print(
            f"Processed {index + 1}/{len(data)} receipts"
        )


data["Total_V7_Predicted"] = total_predictions

data["Total_V7_Source_Line"] = source_lines

data["Total_V7_Raw_Amount"] = raw_amounts

data["Total_V7_Candidate_Trace"] = candidate_traces

data["Total_V7_Source"] = "V7"


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate_total(df, prediction_col):

    valid = df[

        df["Total_Ground_Truth"].notna()

    ].copy()


    valid["GT_Number"] = valid[

        "Total_Ground_Truth"

    ].apply(normalize_total)


    valid["Pred_Number"] = valid[

        prediction_col

    ].apply(normalize_total)


    valid["Has_Prediction"] = (

        valid["Pred_Number"].notna()

    )


    valid["Correct"] = (

        valid["GT_Number"].notna()

        & valid["Pred_Number"].notna()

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

        "Model": prediction_col,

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


v6_metrics = evaluate_total(

    data,

    "Total_Predicted"

)


v7_metrics = evaluate_total(

    data,

    "Total_V7_Predicted"

)


metrics_df = pd.DataFrame([

    v6_metrics,

    v7_metrics

])


# ============================================================
# 9. ERROR ANALYSIS
# ============================================================

errors = []


for _, row in data.iterrows():

    gt = normalize_total(
        row["Total_Ground_Truth"]
    )

    pred = normalize_total(
        row["Total_V7_Predicted"]
    )


    if gt is None:

        continue


    correct = (

        pred is not None

        and np.isclose(
            gt,
            pred,
            atol=0.001
        )

    )


    if not correct:

        difference = (

            abs(gt - pred)

            if pred is not None else None

        )


        errors.append({

            "Receipt_ID": row["Receipt_ID"],

            "Ground_Truth": row["Total_Ground_Truth"],

            "V6_Prediction": row["Total_Predicted"],

            "V7_Prediction": row["Total_V7_Predicted"],

            "Absolute_Error": difference,

            "V7_Source_Line": row["Total_V7_Source_Line"],

            "V7_Raw_Amount": row["Total_V7_Raw_Amount"],

            "V7_Candidate_Trace": row[
                "Total_V7_Candidate_Trace"
            ]

        })


errors_df = pd.DataFrame(errors)


# ============================================================
# 10. V6 VS V7 RECEIPT TRANSITIONS
# ============================================================

transitions = []


for _, row in data.iterrows():

    gt = normalize_total(
        row["Total_Ground_Truth"]
    )

    v6_pred = normalize_total(
        row["Total_Predicted"]
    )

    v7_pred = normalize_total(
        row["Total_V7_Predicted"]
    )


    if gt is None:

        continue


    v6_correct = (

        v6_pred is not None

        and np.isclose(
            gt,
            v6_pred,
            atol=0.001
        )

    )


    v7_correct = (

        v7_pred is not None

        and np.isclose(
            gt,
            v7_pred,
            atol=0.001
        )

    )


    if v6_correct and v7_correct:

        result = "Correct in both"

    elif v6_correct and not v7_correct:

        result = "V6 only correct"

    elif not v6_correct and v7_correct:

        result = "V7 only correct"

    else:

        result = "Incorrect in both"


    transitions.append({

        "Receipt_ID": row["Receipt_ID"],

        "Ground_Truth": row["Total_Ground_Truth"],

        "V6_Prediction": row["Total_Predicted"],

        "V7_Prediction": row["Total_V7_Predicted"],

        "Transition": result

    })


transitions_df = pd.DataFrame(transitions)


# ============================================================
# 11. SAVE OUTPUT FILES
# ============================================================

comparison_file = os.path.join(

    OUTPUT_DIR,

    "training_total_comparison_v7.csv"

)


metrics_file = os.path.join(

    OUTPUT_DIR,

    "total_evaluation_metrics_v7.csv"

)


errors_file = os.path.join(

    OUTPUT_DIR,

    "total_extraction_errors_v7.csv"

)


transitions_file = os.path.join(

    OUTPUT_DIR,

    "total_v6_v7_transitions.csv"

)


candidates_file = os.path.join(

    OUTPUT_DIR,

    "total_candidate_analysis_v7.csv"

)


summary_file = os.path.join(

    OUTPUT_DIR,

    "v7_summary.txt"

)


data[[

    "Receipt_ID",

    "Total_Ground_Truth",

    "Total_Predicted",

    "Total_V7_Predicted",

    "Total_V7_Source_Line",

    "Total_V7_Raw_Amount",

    "Total_V7_Candidate_Trace"

]].to_csv(

    comparison_file,

    index=False

)


metrics_df.to_csv(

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


pd.DataFrame(

    all_candidate_rows

).to_csv(

    candidates_file,

    index=False

)


# ============================================================
# 12. PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)

print("V6 VS V7 TOTAL EXTRACTION RESULTS")

print("=" * 75)


print(
    metrics_df.to_string(index=False)
)


print("\nV6 VS V7 TRANSITIONS")

print("-" * 75)


print(

    transitions_df["Transition"]

    .value_counts()

    .to_string()

)


print("\nV7 TOTAL ERRORS:", len(errors_df))


print("\nOUTPUT FILES")

print("-" * 75)


print("Comparison :", comparison_file)

print("Metrics    :", metrics_file)

print("Errors     :", errors_file)

print("Transitions:", transitions_file)

print("Candidates :", candidates_file)


# ============================================================
# 13. SAVE SUMMARY
# ============================================================

with open(

    summary_file,

    "w",

    encoding="utf-8"

) as file:

    file.write(
        "RULE-BASED ENTITY EXTRACTION - VERSION 7\n"
    )

    file.write(
        "ADVANCED TOTAL CANDIDATE RANKING\n"
    )

    file.write("=" * 70 + "\n\n")


    file.write("Prediction sources:\n")

    file.write("Company : V6\n")

    file.write("Address : V6\n")

    file.write("Date    : V6\n")

    file.write("Total   : V7\n\n")


    file.write("Evaluation metrics:\n")

    file.write(
        metrics_df.to_string(index=False)
    )


    file.write("\n\nV6 versus V7 transitions:\n")

    file.write(

        transitions_df["Transition"]

        .value_counts()

        .to_string()

    )


    file.write(
        f"\n\nV7 total errors: {len(errors_df)}\n"
    )


    file.write(

        "\nPredictions are generated from OCR text only. "

        "Ground-truth totals are used exclusively for evaluation.\n"

    )


print("\nSummary saved:", summary_file)

print("\nV7 TOTAL EXTRACTION COMPLETED!")
