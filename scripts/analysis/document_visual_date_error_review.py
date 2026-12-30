
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Date_Error_Source_Analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 2. MANUAL VISUAL REVIEW RESULTS
# ---------------------------------------------------------

records = [
    ["X51005230659", "2018-01-08", "08/01/2018", "06/01/2018",
     "OCR_Recognition_Error", "Printed day appears as 08; OCR reads 06."],

    ["X51005361908", "2018-03-15", "15/03/2018", "16/03/2018",
     "OCR_Recognition_Error", "Printed day appears as 15; OCR reads 16."],

    ["X51005676548", "2018-01-15", "15/01/2018", "16/01/2018",
     "OCR_Recognition_Error", "Printed day appears as 15; OCR reads 16."],

    ["X51005719905", "2018-03-25", "25/03/2018", "26/03/2018",
     "OCR_Recognition_Error", "Printed day appears as 25; OCR reads 26."],

    ["X51006008083", "2018-03-25", "25/03/2018", "26/03/2018",
     "OCR_Recognition_Error", "Printed day appears as 25; OCR reads 26."],

    ["X51006334927", "2016-11-11", "11/11/2016", "07/11/2016",
     "OCR_or_Image_Quality", "Date area is partly obscured; visual reading is less certain."],

    ["X51006349083", "2018-04-19", "19/04/2018", "19/04/2016",
     "OCR_Recognition_Error", "Printed year appears as 2018; OCR reads 2016."],

    ["X51006556648", "2017-08-20", "20/08/2017", "26/08/2017",
     "Candidate_Selection_Error", "Correct date is also present in OCR candidates, but the wrong candidate was selected."],

    ["X51006556728", "2017-08-07", "07/08/2017", "07/28/2017",
     "OCR_Recognition_Error", "OCR misreads the month, producing an invalid date."],

    ["X51006619569", "2016-02-01", "01-02-16", "01-02-14",
     "OCR_Recognition_Error", "Printed year is 16; OCR reads 14."],

    ["X51006619570", "2016-02-21", "21-02-16", "21-02-14",
     "OCR_Recognition_Error", "Printed year is 16; OCR reads 14."],

    ["X51006619863", "2016-06-08", "08-06-16", "08-04-14",
     "OCR_Recognition_Error", "OCR misreads both month and year."],

    ["X51006620437", "2016-09-20", "20-09-16", "20-09-14",
     "OCR_Recognition_Error", "Printed year is 16; OCR reads 14."],

    ["X51006733495", "2016-10-19", "19-10-16", "19-10-14",
     "OCR_Recognition_Error", "Printed year is 16; OCR reads 14."],

    ["X51007846282", "2018-06-02", "02/06/2018", "02/08/2018",
     "OCR_Recognition_Error", "Printed month appears as 06; OCR reads 08."],

    ["X51008042787", "2018-05-01", "01/05/2018", "01/08/2018",
     "Candidate_Selection_Error", "Correct date is present among OCR candidates, but another candidate was selected."]
]

columns = [
    "Receipt_ID",
    "Ground_Truth",
    "Printed_Date_Visual_Review",
    "OCR_or_Model_Date",
    "Visual_Error_Category",
    "Investigation_Notes"
]

review_df = pd.DataFrame(records, columns=columns)

# ---------------------------------------------------------
# 3. SAVE DETAILED CSV
# ---------------------------------------------------------

csv_path = OUTPUT_DIR / "manual_visual_date_error_review.csv"

review_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------
# 4. CATEGORY SUMMARY
# ---------------------------------------------------------

summary = (
    review_df
    .groupby("Visual_Error_Category")
    .size()
    .reset_index(name="Receipt_Count")
    .sort_values("Receipt_Count", ascending=False)
)

summary_path = OUTPUT_DIR / "manual_visual_date_error_summary.csv"

summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------
# 5. GENERATE TEXT REPORT
# ---------------------------------------------------------

report_path = OUTPUT_DIR / "manual_visual_date_error_review_report.txt"

total = len(review_df)

report_lines = [
    "=" * 75,
    "MANUAL VISUAL DATE ERROR REVIEW",
    "INTELLIGENT DOCUMENT UNDERSTANDING PROJECT",
    "=" * 75,
    "",
    f"Total visually reviewed receipts: {total}",
    "",
    "CATEGORY SUMMARY",
    "-" * 75,
    summary.to_string(index=False),
    "",
    "INTERPRETATION",
    "-" * 75,
    (
        "The visual investigation indicates that most inspected date "
        "errors involve OCR recognition problems, including incorrect "
        "day, month, or year characters."
    ),
    (
        "Two receipts contain the correct date among the OCR candidates, "
        "but the extraction system selects a different candidate."
    ),
    (
        "One receipt has a partly obscured date area, so its visual "
        "interpretation is less certain."
    ),
    "",
    "RESEARCH IMPLICATION",
    "-" * 75,
    (
        "Date extraction performance depends on both OCR recognition "
        "quality and the subsequent date candidate extraction and "
        "selection process."
    ),
    (
        "These observations are error-analysis findings. They should "
        "not be used to tune the final system against the held-out "
        "test set."
    ),
    "",
    "RECEIPT-LEVEL DETAILS",
    "-" * 75,
    review_df.to_string(index=False),
    "",
    "=" * 75,
    "END OF REPORT",
    "=" * 75
]

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# ---------------------------------------------------------
# 6. DISPLAY RESULTS
# ---------------------------------------------------------

print("=" * 75)
print("MANUAL VISUAL DATE ERROR REVIEW COMPLETED")
print("=" * 75)

print("\nDetailed review:")
print(review_df.to_string(index=False))

print("\nCategory summary:")
print(summary.to_string(index=False))

print("\nFiles saved:")
print(csv_path)
print(summary_path)
print(report_path)

print("\nTotal reviewed receipts:", total)
print("\nReview completed successfully.")
