
import pandas as pd
from pathlib import Path

file_path = Path(
    "Output/NLP_Entity_Extraction/Training_OCR_PSM6/"
    "training_ocr_text.csv"
)

print("=" * 75)
print("TRAINING OCR TEXT INSPECTION")
print("=" * 75)

df = pd.read_csv(file_path)

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("-" * 50)
print("Total records:", len(df))
print("Columns:", list(df.columns))
print("Duplicate receipt IDs:", df["Receipt_ID"].duplicated().sum())

# 2. OCR status
print("\n2. OCR STATUS")
print("-" * 50)
print(df["OCR_Status"].value_counts(dropna=False))

# 3. Inspect first three receipts
print("\n3. SAMPLE OCR TEXT")
print("=" * 75)

for _, row in df.head(3).iterrows():
    print("\nReceipt ID:", row["Receipt_ID"])
    print("-" * 75)

    ocr_text = str(row["OCR_Text"])

    print(ocr_text[:2000])

    if len(ocr_text) > 2000:
        print("\n[Text shortened for display]")

    print("\nCharacter count:", len(ocr_text))
    print("Word count:", len(ocr_text.split()))
    print("Number of lines:", len(ocr_text.splitlines()))

# 4. Inspect empty OCR receipts
print("\n4. EMPTY OCR RECEIPTS")
print("=" * 75)

empty_df = df[
    df["OCR_Text"].isna()
    | (df["OCR_Text"].astype(str).str.strip() == "")
]

print("Empty receipts:", len(empty_df))

if not empty_df.empty:
    print(empty_df["Receipt_ID"].to_string(index=False))

# 5. Text length statistics
print("\n5. OCR TEXT LENGTH STATISTICS")
print("=" * 75)

df["Word_Count"] = (
    df["OCR_Text"].fillna("").astype(str).str.split().str.len()
)

print(df["Word_Count"].describe())

print("\nINSPECTION COMPLETED")
