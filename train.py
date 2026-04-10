"""
This code has the training logic for property address classifier.
Compares LinearSVC, LogisticRegression, Naive Bayes -> picks the best by Macro F1.
"""

import pandas as pd
import numpy as np
import joblib
from preprocess import clean
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import MaxAbsScaler

# Load the dataset 
excel       = pd.read_excel("task_dataset.xlsx", sheet_name=None)
train       = excel["training_dataset"]
val         = excel["validation_dataset"]

# Removes Noise and Standardizes the text
train["text"] = train["property_address"].apply(clean)
val["text"]   = val["property_address"].apply(clean)

# Vectorization
# Word Level
vec_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000,
                           sublinear_tf=True, analyzer="word")
# Character Level
vec_char = TfidfVectorizer(ngram_range=(2, 6), min_df=3, max_features=20000,
                           sublinear_tf=True, analyzer="char_wb")

train_len = csr_matrix(np.log1p(train["property_address"].str.len()).values.reshape(-1, 1))
val_len   = csr_matrix(np.log1p(val["property_address"].str.len()).values.reshape(-1, 1))

# Hybrid Representation 
X_train = hstack([vec_word.fit_transform(train["text"]),
                  vec_char.fit_transform(train["text"]), train_len])
X_val   = hstack([vec_word.transform(val["text"]),
                  vec_char.transform(val["text"]), val_len])

# Labelling
le      = LabelEncoder()
y_train = le.fit_transform(train["categories"])
y_val   = le.transform(val["categories"])

# Considering 3 models to compare
# LinearSVC
# Logistic Regression
# Naive Bayes
candidates = {
    "LinearSVC": CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=2000, class_weight="balanced", random_state=42), cv=3
    ),
    "LogisticRegression": LogisticRegression(
        C=5, max_iter=1000, solver="saga", class_weight="balanced", random_state=42
    ),
    "NaiveBayes": MultinomialNB(),
}

# Training and printing result
print(f"\n{'Model':<22} {'Accuracy':>10} {'Macro F1':>10}")
print("-" * 44)

results = {}
for name, model in candidates.items():
    X_tr, X_vl = X_train, X_val
    if name == "NaiveBayes":
        scaler = MaxAbsScaler()
        X_tr = scaler.fit_transform(X_train)
        X_vl = scaler.transform(X_val)

    model.fit(X_tr, y_train)
    predict    = model.predict(X_vl)
    acc      = accuracy_score(y_val, predict)
    macro_f1 = f1_score(y_val, predict, average="macro")
    results[name] = {"model": model, "acc": acc, "f1": macro_f1}
    print(f"{name:<22} {acc:>10.4f} {macro_f1:>10.4f}")

# Pick best & save 
best_name  = max(results, key=lambda k: results[k]["f1"])
best_model = results[best_name]["model"]

print(f"\nBest model : {best_name}")
print(f"Accuracy   : {results[best_name]['acc']:.4f}")
print(f"Macro F1   : {results[best_name]['f1']:.4f}")

joblib.dump(best_model,                           "model.pkl")
joblib.dump({"word": vec_word, "char": vec_char}, "vectorizer.pkl")
joblib.dump(le,                                   "label_encoder.pkl")
print("Artifacts saved.")