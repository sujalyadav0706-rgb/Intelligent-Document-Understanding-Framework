
import os
import shutil
from pathlib import Path

import pandas as pd


# ============================================================
# DATE ERROR INVESTIGATION
# INTELLIGENT DOCUMENT UNDERSTANDING PROJECT
#
# Uses existing test comparison results.
# Does NOT rerun OCR or extraction.
# ============================================================


BASE_DIR = Path(__file__).resolve().parents[2]

COMPARISON_FILE = (
    BASE_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Company_Address_Date_Test_Evaluation"
    / "company_address_date_test_comparison.csv"
)

IMAGE_DIR = (
    BASE_DIR
    / "Dataset"
    / "Raw"
    / "test"
    / "images"
)

OUTPUT_DIR = (
    BASE_DIR
    / "Output"
    / "NLP_Entity_Extraction"
    / "V8_1_Test_Evaluation"
    / "Date_Error_Investigation"
)

COPIED_IMAGE_DIR = OUTPUT_DIR / "Incorrect_Date_Receipt_Images"


# ============================================================
# 1. CREATE OUTPUT FOLDERS
# ============================================================

def create_output_folders():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    COPIED_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Output folders ready.")


# ============================================================
# 2. LOAD EXISTING TEST COMPARISON
# ============================================================

def load_comparison():

    print("\nLoading existing test comparison...")

    if not COMPARISON_FILE.exists():

        raise FileNotFoundError(
            f"Comparison file not found:\n{COMPARISON_FILE}"
        )

    df = pd.read_csv(
        COMPARISON_FILE,
        dtype={"Receipt_ID": str}
    )

    required_columns = [
        "Receipt_ID",
        "Date_Ground_Truth",
        "Date_Predicted",
        "Date_Correct",
        "Date_Source",
        "OCR_Text"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("Comparison records:", len(df))

    return df


# ============================================================
# 3. IDENTIFY INCORRECT NON-EMPTY DATE PREDICTIONS
# ============================================================

def identify_date_errors(df):

    print("\nIdentifying incorrect non-empty date predictions...")

    df["Date_Ground_Truth"] = (
        df["Date_Ground_Truth"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["Date_Predicted"] = (
        df["Date_Predicted"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["Date_Correct"] = (
        df["Date_Correct"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    errors = df[
        (df["Date_Ground_Truth"] != "")
        &
        (df["Date_Predicted"] != "")
        &
        (df["Date_Correct"].isin(["false", "0"]))
    ].copy()

    errors = errors[
        [
            "Receipt_ID",
            "Date_Ground_Truth",
            "Date_Predicted",
            "Date_Source",
            "OCR_Text"
        ]
    ]

    errors = errors.sort_values(
        by="Receipt_ID"
    ).reset_index(drop=True)

    print("Incorrect non-empty date predictions:", len(errors))

    if len(errors) != 16:

        print(
            "\nWARNING: Expected 16 incorrect non-empty predictions."
        )

        print(
            "Actual number found:",
            len(errors)
        )

    return errors


# ============================================================
# 4. FIND ORIGINAL RECEIPT IMAGE
# ============================================================

def find_receipt_image(receipt_id):

    supported_extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff"
    ]

    # First check direct filename matches.
    for extension in supported_extensions:

        candidate = IMAGE_DIR / (
            receipt_id + extension
        )

        if candidate.exists():

            return candidate

    # Fallback: search recursively using the exact stem.
    for candidate in IMAGE_DIR.rglob("*"):

        if (
            candidate.is_file()
            and candidate.stem == receipt_id
            and candidate.suffix.lower() in supported_extensions
        ):

            return candidate

    return None


# ============================================================
# 5. COPY ORIGINAL IMAGES
# ============================================================

def copy_receipt_images(errors):

    print("\nFinding and copying original receipt images...")

    copied_records = []

    missing_records = []

    for _, row in errors.iterrows():

        receipt_id = str(
            row["Receipt_ID"]
        ).strip()

        image_path = find_receipt_image(
            receipt_id
        )

        if image_path is None:

            missing_records.append(receipt_id)

            print(
                f"IMAGE NOT FOUND: {receipt_id}"
            )

            continue

        destination = (
            COPIED_IMAGE_DIR
            / image_path.name
        )

        shutil.copy2(
            image_path,
            destination
        )

        copied_records.append({

            "Receipt_ID": receipt_id,

            "Original_Image": str(image_path),

            "Copied_Image": str(destination)

        })

        print(
            f"Copied: {receipt_id}"
        )

    copied_df = pd.DataFrame(
        copied_records,
        columns=[
            "Receipt_ID",
            "Original_Image",
            "Copied_Image"
        ]
    )

    missing_df = pd.DataFrame({

        "Receipt_ID": missing_records

    })

    return copied_df, missing_df


# ============================================================
# 6. SAVE INVESTIGATION FILES
# ============================================================

def save_investigation_files(
    errors,
    copied_df,
    missing_df
):

    print("\nSaving investigation files...")

    errors_file = (
        OUTPUT_DIR
        / "incorrect_date_predictions.csv"
    )

    copied_file = (
        OUTPUT_DIR
        / "copied_receipt_images.csv"
    )

    missing_file = (
        OUTPUT_DIR
        / "missing_receipt_images.csv"
    )

    report_file = (
        OUTPUT_DIR
        / "date_error_investigation_report.txt"
    )

    errors.to_csv(
        errors_file,
        index=False,
        encoding="utf-8-sig"
    )

    copied_df.to_csv(
        copied_file,
        index=False,
        encoding="utf-8-sig"
    )

    missing_df.to_csv(
        missing_file,
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "DATE ERROR INVESTIGATION\n"
        )

        file.write(
            "INTELLIGENT DOCUMENT UNDERSTANDING\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(
            f"Incorrect non-empty date predictions: {len(errors)}\n"
        )

        file.write(
            f"Original images found and copied: {len(copied_df)}\n"
        )

        file.write(
            f"Original images not found: {len(missing_df)}\n\n"
        )

        file.write(
            "INCORRECT DATE PREDICTIONS\n"
        )

        file.write("-" * 70 + "\n")

        for _, row in errors.iterrows():

            file.write(
                f"\nReceipt ID: {row['Receipt_ID']}\n"
            )

            file.write(
                f"Ground truth: {row['Date_Ground_Truth']}\n"
            )

            file.write(
                f"Prediction: {row['Date_Predicted']}\n"
            )

            file.write(
                f"Extraction source: {row['Date_Source']}\n"
            )

        file.write("\n\nIMAGE AVAILABILITY\n")

        file.write("-" * 70 + "\n")

        if missing_df.empty:

            file.write(
                "All original receipt images were found.\n"
            )

        else:

            for receipt_id in missing_df["Receipt_ID"]:

                file.write(
                    f"Image not found: {receipt_id}\n"
                )

    return [
        errors_file,
        copied_file,
        missing_file,
        report_file
    ]


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "DATE ERROR INVESTIGATION"
    )

    print("=" * 70)

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"Test image folder not found:\n{IMAGE_DIR}"
        )

    create_output_folders()

    comparison = load_comparison()

    errors = identify_date_errors(
        comparison
    )

    copied_df, missing_df = copy_receipt_images(
        errors
    )

    output_files = save_investigation_files(
        errors,
        copied_df,
        missing_df
    )

    print("\n" + "=" * 70)

    print(
        "DATE ERROR INVESTIGATION SUMMARY"
    )

    print("=" * 70)

    print(
        "Incorrect non-empty date predictions:",
        len(errors)
    )

    print(
        "Original images copied:",
        len(copied_df)
    )

    print(
        "Original images missing:",
        len(missing_df)
    )

    print("\nINCORRECT DATE PREDICTIONS")

    print("-" * 70)

    if errors.empty:

        print("No incorrect non-empty predictions found.")

    else:

        print(
            errors[
                [
                    "Receipt_ID",
                    "Date_Ground_Truth",
                    "Date_Predicted"
                ]
            ].to_string(index=False)
        )

    print("\nOUTPUT FILES")

    print("-" * 70)

    for path in output_files:

        print(path)

    print("\nCOPIED IMAGE FOLDER")

    print(COPIED_IMAGE_DIR)

    print("\n" + "=" * 70)

    print(
        "DATE ERROR INVESTIGATION PREPARATION COMPLETED"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
