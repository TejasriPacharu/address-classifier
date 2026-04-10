"""
This code evaluates the best saved model on the validation set.
Outputs: classification report + confusion matrix image.
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import clean

# Load artifacts
model = joblib.load("model.pkl")
vecs  = joblib.load("vectorizer.pkl")
le    = joblib.load("label_encoder.pkl")

# Load validation data 
val         = pd.read_excel("task_dataset.xlsx", sheet_name="validation_dataset")
val["text"] = val["property_address"].apply(clean)

val_len = csr_matrix(np.log1p(val["property_address"].str.len()).values.reshape(-1, 1))
X_val   = hstack([vecs["word"].transform(val["text"]),
                  vecs["char"].transform(val["text"]), val_len])

y_val = le.transform(val["categories"])
preds = model.predict(X_val)

# Classification report 
labels = le.classes_.tolist()
print(classification_report(y_val, preds, target_names=labels))

pd.DataFrame(
    classification_report(y_val, preds, target_names=labels, output_dict=True)
).T.to_csv("classification_report.csv")

# Confusion matrix 
cm      = confusion_matrix(y_val, preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, data, fmt, title in zip(axes, [cm, cm_norm], ["d", ".2f"], ["Counts", "Normalised"]):
    sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(f"Confusion Matrix ({title})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved: classification_report.csv, confusion_matrix.png")