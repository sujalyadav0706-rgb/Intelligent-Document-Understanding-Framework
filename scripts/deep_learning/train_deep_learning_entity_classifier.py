
import os
import json
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
MAX_LENGTH = 128
EMBEDDING_DIM = 16
FILTERS = 24
BATCH_SIZE = 256
MAX_EPOCHS = 3
PATIENCE = 1
OTHER_MULTIPLIER = 4

CLASS_NAMES = ["Address", "Company", "Date", "Other", "Total"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    PROJECT_ROOT
    / "Output"
    / "NLP_Entity_Extraction"
    / "Machine_Learning_Baseline_V1"
    / "ml_candidate_weak_labels.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Output"
    / "Deep_Learning"
    / "Character_CNN_Baseline_V2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


# ============================================================
# 2. REPRODUCIBILITY AND CPU SETTINGS
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(2)

print("=" * 72)
print("CHARACTER CNN - DEEP LEARNING BASELINE V2")
print("=" * 72)

print("Device:", DEVICE)
print("Maximum epochs:", MAX_EPOCHS)
print("Maximum sequence length:", MAX_LENGTH)
print("Batch size:", BATCH_SIZE)


# ============================================================
# 3. LOAD CANDIDATE DATA
# ============================================================

print("\nLoading candidate dataset...")

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input CSV not found: {INPUT_CSV}"
    )

df = pd.read_csv(INPUT_CSV)

required_columns = [
    "Receipt_ID",
    "Candidate_Text",
    "Label",
    "Line_Position",
    "Total_Lines",
    "Window_Size",
    "Best_Similarity"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(
    subset=["Receipt_ID", "Candidate_Text", "Label"]
).copy()

df["Receipt_ID"] = df["Receipt_ID"].astype(str)
df["Candidate_Text"] = df["Candidate_Text"].astype(str)
df["Label"] = df["Label"].astype(str)

df = df[df["Label"].isin(CLASS_NAMES)].copy()

print("Total candidate records:", len(df))
print("\nOriginal class distribution:")
print(df["Label"].value_counts().reindex(CLASS_NAMES, fill_value=0))


# ============================================================
# 4. RECEIPT-LEVEL TRAIN / VALIDATION SPLIT
# ============================================================

print("\nCreating receipt-level split...")

receipt_ids = df["Receipt_ID"].unique()

train_receipts, validation_receipts = train_test_split(
    receipt_ids,
    test_size=0.20,
    random_state=SEED
)

train_df = df[
    df["Receipt_ID"].isin(train_receipts)
].copy()

validation_df = df[
    df["Receipt_ID"].isin(validation_receipts)
].copy()

print("Training receipts:", len(train_receipts))
print("Validation receipts:", len(validation_receipts))

overlap = (
    set(train_df["Receipt_ID"])
    & set(validation_df["Receipt_ID"])
)

if overlap:
    raise RuntimeError(
        "Receipt leakage detected between training and validation!"
    )

print("Receipt leakage check: PASSED")

print("\nTraining candidates before sampling:", len(train_df))
print("Validation candidates:", len(validation_df))


# ============================================================
# 5. REDUCE THE MAJORITY CLASS
# ============================================================

print("\nReducing majority class for efficient CPU training...")

minority_df = train_df[
    train_df["Label"] != "Other"
].copy()

other_df = train_df[
    train_df["Label"] == "Other"
].copy()

minority_count = len(minority_df)

target_other_count = min(
    len(other_df),
    minority_count * OTHER_MULTIPLIER
)

if target_other_count > 0:
    sampled_other_df = other_df.sample(
        n=target_other_count,
        random_state=SEED
    )
else:
    sampled_other_df = other_df.iloc[0:0]

balanced_train_df = pd.concat(
    [minority_df, sampled_other_df],
    ignore_index=True
)

balanced_train_df = balanced_train_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

print("Training candidates after sampling:", len(balanced_train_df))
print("\nSampled training distribution:")
print(
    balanced_train_df["Label"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)

print("\nValidation distribution (unchanged):")
print(
    validation_df["Label"]
    .value_counts()
    .reindex(CLASS_NAMES, fill_value=0)
)


# ============================================================
# 6. CHARACTER VOCABULARY
# ============================================================

print("\nBuilding character vocabulary...")

PAD_TOKEN = "<PAD>"
UNKNOWN_TOKEN = "<UNK>"

characters = set()

for value in train_df["Candidate_Text"]:
    characters.update(value.lower())

vocabulary = {
    PAD_TOKEN: 0,
    UNKNOWN_TOKEN: 1
}

for character in sorted(characters):
    if character not in vocabulary:
        vocabulary[character] = len(vocabulary)

print("Vocabulary size:", len(vocabulary))


def encode_text(value):
    value = str(value).lower()

    encoded = [
        vocabulary.get(character, vocabulary[UNKNOWN_TOKEN])
        for character in value[:MAX_LENGTH]
    ]

    if len(encoded) < MAX_LENGTH:
        encoded.extend(
            [vocabulary[PAD_TOKEN]]
            * (MAX_LENGTH - len(encoded))
        )

    return encoded


# ============================================================
# 7. NUMERIC FEATURES
# ============================================================

def create_numeric_features(dataframe):

    line_position = pd.to_numeric(
        dataframe["Line_Position"],
        errors="coerce"
    ).fillna(0).to_numpy(dtype=np.float32)

    total_lines = pd.to_numeric(
        dataframe["Total_Lines"],
        errors="coerce"
    ).fillna(1).to_numpy(dtype=np.float32)

    window_size = pd.to_numeric(
        dataframe["Window_Size"],
        errors="coerce"
    ).fillna(1).to_numpy(dtype=np.float32)

    similarity = pd.to_numeric(
        dataframe["Best_Similarity"],
        errors="coerce"
    ).fillna(0).to_numpy(dtype=np.float32)

    safe_total_lines = np.maximum(total_lines, 1)

    relative_position = (
        line_position / safe_total_lines
    )

    normalized_total_lines = (
        np.log1p(np.maximum(total_lines, 0))
        / np.log1p(max(float(np.max(total_lines)), 1))
    )

    normalized_window_size = window_size / 3.0

    similarity = np.clip(similarity, 0, 1)

    features = np.column_stack([
        relative_position,
        normalized_total_lines,
        normalized_window_size,
        similarity
    ]).astype(np.float32)

    return np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


# ============================================================
# 8. CONVERT DATA TO TENSORS
# ============================================================

label_to_id = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}

id_to_label = {
    index: label
    for label, index in label_to_id.items()
}


def prepare_tensors(dataframe):

    text_array = np.asarray(
        [
            encode_text(value)
            for value in dataframe["Candidate_Text"]
        ],
        dtype=np.int64
    )

    numeric_array = create_numeric_features(dataframe)

    label_array = np.asarray(
        [
            label_to_id[label]
            for label in dataframe["Label"]
        ],
        dtype=np.int64
    )

    return (
        torch.tensor(text_array, dtype=torch.long),
        torch.tensor(numeric_array, dtype=torch.float32),
        torch.tensor(label_array, dtype=torch.long)
    )


print("\nPreparing training tensors...")

X_train_text, X_train_numeric, y_train = prepare_tensors(
    balanced_train_df
)

X_val_text, X_val_numeric, y_val = prepare_tensors(
    validation_df
)

print("Training text tensor:", tuple(X_train_text.shape))
print("Validation text tensor:", tuple(X_val_text.shape))


# ============================================================
# 9. DATA LOADERS
# ============================================================

train_dataset = TensorDataset(
    X_train_text,
    X_train_numeric,
    y_train
)

validation_dataset = TensorDataset(
    X_val_text,
    X_val_numeric,
    y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=512,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 10. CHARACTER CNN MODEL
# ============================================================

class CharacterCNN(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        filters,
        number_of_classes
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.conv3 = nn.Conv1d(
            embedding_dim,
            filters,
            kernel_size=3,
            padding=1
        )

        self.conv5 = nn.Conv1d(
            embedding_dim,
            filters,
            kernel_size=5,
            padding=2
        )

        self.activation = nn.ReLU()

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.numeric_network = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(filters * 2 + 8, 48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, number_of_classes)
        )

    def forward(self, text_input, numeric_input):

        embedded = self.embedding(text_input)

        embedded = embedded.transpose(1, 2)

        feature3 = self.activation(
            self.conv3(embedded)
        )

        feature5 = self.activation(
            self.conv5(embedded)
        )

        feature3 = self.pool(feature3).squeeze(-1)
        feature5 = self.pool(feature5).squeeze(-1)

        numeric_features = self.numeric_network(
            numeric_input
        )

        combined = torch.cat(
            [
                feature3,
                feature5,
                numeric_features
            ],
            dim=1
        )

        return self.classifier(combined)


model = CharacterCNN(
    vocab_size=len(vocabulary),
    embedding_dim=EMBEDDING_DIM,
    filters=FILTERS,
    number_of_classes=len(CLASS_NAMES)
).to(DEVICE)

print("\nModel architecture:")
print(model)


# ============================================================
# 11. CLASS WEIGHTS
# ============================================================

class_counts = np.bincount(
    y_train.numpy(),
    minlength=len(CLASS_NAMES)
)

if np.any(class_counts == 0):
    raise RuntimeError(
        "At least one class is absent from training data."
    )

weights = np.sqrt(
    len(y_train)
    / (len(CLASS_NAMES) * class_counts)
)

weights = weights / weights.mean()

class_weights = torch.tensor(
    weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nClass weights:")

for label, weight in zip(CLASS_NAMES, weights):
    print(f"{label}: {weight:.4f}")


# ============================================================
# 12. LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 13. VALIDATION FUNCTION
# ============================================================

def evaluate_model():

    model.eval()

    all_predictions = []
    all_actual = []

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():

        for text_batch, numeric_batch, labels in validation_loader:

            text_batch = text_batch.to(DEVICE)
            numeric_batch = numeric_batch.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(
                text_batch,
                numeric_batch
            )

            loss = criterion(logits, labels)

            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_actual.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / max(total_samples, 1)

    macro_f1 = precision_recall_fscore_support(
        all_actual,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )[2]

    return (
        average_loss,
        np.asarray(all_actual),
        np.asarray(all_predictions),
        float(macro_f1)
    )


# ============================================================
# 14. TRAINING LOOP
# ============================================================

print("\n" + "=" * 72)
print("STARTING CPU TRAINING")
print("=" * 72)

best_macro_f1 = -1.0
best_state = None
epochs_without_improvement = 0

training_start = time.time()

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    epoch_loss = 0.0
    samples_seen = 0

    epoch_start = time.time()

    for batch_index, (
        text_batch,
        numeric_batch,
        labels
    ) in enumerate(train_loader, start=1):

        text_batch = text_batch.to(DEVICE)
        numeric_batch = numeric_batch.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            text_batch,
            numeric_batch
        )

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        epoch_loss += loss.item() * batch_size
        samples_seen += batch_size

    average_train_loss = (
        epoch_loss / max(samples_seen, 1)
    )

    val_loss, actual, predicted, macro_f1 = evaluate_model()

    epoch_time = time.time() - epoch_start

    accuracy = accuracy_score(actual, predicted)

    print("\n" + "-" * 60)
    print(f"Epoch {epoch}/{MAX_EPOCHS}")
    print(f"Training loss: {average_train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation macro F1: {macro_f1:.4f}")
    print(f"Epoch duration: {epoch_time:.2f} seconds")

    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_state,
                "vocabulary": vocabulary,
                "label_to_id": label_to_id,
                "max_length": MAX_LENGTH,
                "embedding_dim": EMBEDDING_DIM,
                "filters": FILTERS
            },
            OUTPUT_DIR / "character_cnn_model.pt"
        )

        print("Best model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ============================================================
# 15. LOAD BEST MODEL
# ============================================================

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)


# ============================================================
# 16. FINAL VALIDATION EVALUATION
# ============================================================

print("\n" + "=" * 72)
print("FINAL VALIDATION EVALUATION")
print("=" * 72)

val_loss, actual, predicted, macro_f1 = evaluate_model()

accuracy = accuracy_score(actual, predicted)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
        average="weighted",
        zero_division=0
    )
)

macro_precision, macro_recall, _, _ = (
    precision_recall_fscore_support(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )
)

report = classification_report(
    actual,
    predicted,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    zero_division=0
)

matrix = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(CLASS_NAMES)))
)

print("\nClassification report:")
print(report)

print("Validation accuracy:", round(accuracy, 4))
print("Weighted precision:", round(weighted_precision, 4))
print("Weighted recall:", round(weighted_recall, 4))
print("Weighted F1:", round(weighted_f1, 4))
print("Macro F1:", round(macro_f1, 4))


# ============================================================
# 17. SAVE VALIDATION PREDICTIONS
# ============================================================

prediction_df = validation_df.copy()

prediction_df["Predicted_Label"] = [
    id_to_label[int(value)]
    for value in predicted
]

prediction_df["Prediction_Correct"] = (
    prediction_df["Label"]
    == prediction_df["Predicted_Label"]
)

prediction_df.to_csv(
    OUTPUT_DIR / "cnn_validation_predictions.csv",
    index=False
)


# ============================================================
# 18. SAVE CONFUSION MATRIX
# ============================================================

matrix_df = pd.DataFrame(
    matrix,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

matrix_df.index.name = "Actual_Label"

matrix_df.to_csv(
    OUTPUT_DIR / "cnn_confusion_matrix.csv"
)


# ============================================================
# 19. SAVE CLASSIFICATION REPORT
# ============================================================

report_text = f"""
CHARACTER CNN - DEEP LEARNING BASELINE V2
=========================================

Method:
Character-level Convolutional Neural Network.

Input:
OCR-derived candidate text windows and four numeric features.

Character sequence length:
{MAX_LENGTH}

Embedding dimension:
{EMBEDDING_DIM}

Convolution filters per branch:
{FILTERS}

Training epochs completed:
{epoch}

Training device:
CPU

Original candidate records:
{len(df)}

Training candidates after majority-class sampling:
{len(balanced_train_df)}

Validation candidates:
{len(validation_df)}

Training receipts:
{len(train_receipts)}

Validation receipts:
{len(validation_receipts)}

Receipt leakage check:
PASSED

Class distribution:
{df["Label"].value_counts().to_string()}

Validation metrics:
Accuracy: {accuracy:.4f}
Weighted Precision: {weighted_precision:.4f}
Weighted Recall: {weighted_recall:.4f}
Weighted F1: {weighted_f1:.4f}
Macro Precision: {macro_precision:.4f}
Macro Recall: {macro_recall:.4f}
Macro F1: {macro_f1:.4f}

Classification Report:
{report}

Confusion Matrix:
{matrix_df.to_string()}

IMPORTANT METHODOLOGICAL LIMITATION
----------------------------------

The candidate labels are weak labels generated by approximate
matching against the training annotations.

The validation metrics measure candidate-level classification
performance against these weak labels.

They are NOT ground-truth end-to-end receipt entity extraction
accuracy and must NOT be directly compared with the V8.1
rule-based test-set exact-match accuracy.

The Other class was downsampled only in the training data.
The complete validation dataset was retained.

This experiment is a lightweight deep-learning baseline.
The model was not fine-tuned as a LayoutLMv3 model.
"""

report_path = (
    OUTPUT_DIR / "character_cnn_evaluation_report.txt"
)

report_path.write_text(
    report_text,
    encoding="utf-8"
)


# ============================================================
# 20. SAVE SUMMARY JSON
# ============================================================

summary = {
    "model": "Character CNN",
    "version": "V2",
    "device": str(DEVICE),
    "candidate_records": int(len(df)),
    "training_candidates_after_sampling": int(
        len(balanced_train_df)
    ),
    "validation_candidates": int(len(validation_df)),
    "training_receipts": int(len(train_receipts)),
    "validation_receipts": int(len(validation_receipts)),
    "receipt_leakage": False,
    "epochs_completed": int(epoch),
    "max_sequence_length": MAX_LENGTH,
    "embedding_dimension": EMBEDDING_DIM,
    "convolution_filters": FILTERS,
    "accuracy": float(accuracy),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weak_label_limitation": True,
    "validation_downsampled": False,
    "training_other_multiplier": OTHER_MULTIPLIER
}

with open(
    OUTPUT_DIR / "character_cnn_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 21. FINISH
# ============================================================

total_time = time.time() - training_start

print("\n" + "=" * 72)
print("CHARACTER CNN V2 TRAINING COMPLETED")
print("=" * 72)

print(f"Total training time: {total_time:.2f} seconds")
print(f"Best validation macro F1: {best_macro_f1:.4f}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- character_cnn_model.pt")
print("- cnn_validation_predictions.csv")
print("- cnn_confusion_matrix.csv")
print("- character_cnn_evaluation_report.txt")
print("- character_cnn_summary.json")

print("\nIMPORTANT:")
print("These are candidate-level weak-label evaluation results.")
print("They are not end-to-end entity extraction accuracy.")

print("\nDONE.")
