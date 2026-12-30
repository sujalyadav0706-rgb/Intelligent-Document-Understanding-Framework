import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

path = "Output/NLP_Entity_Extraction/Machine_Learning_Baseline_V1/ml_validation_predictions.csv"

data = pd.read_csv(path)

actual = data["Label"].astype(str)
predicted = data["Predicted_Label"].astype(str)

classes = ["Address", "Company", "Date", "Other", "Total"]

matrix = confusion_matrix(
    actual,
    predicted,
    labels=classes
)

print("\nCORRECTED CONFUSION MATRIX")
print("Class order:", classes)
print(matrix)

print("\nCORRECTED CLASSIFICATION REPORT")
print(classification_report(
    actual,
    predicted,
    labels=classes,
    zero_division=0
))
