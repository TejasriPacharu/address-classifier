"""
This is predict code for testing, you can give a single address or a batch of addresses on the best saved model
Use the below commands to test:
  Single address  : python predict.py "Flat 302, 3rd Floor, Sunshine Apartments, Mumbai"
  Batch from CSV  : python predict.py --file addresses.csv
                    (CSV must have a column named 'property_address')
"""

import sys
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack, csr_matrix

from preprocess import clean

model = joblib.load("model.pkl")
vecs  = joblib.load("vectorizer.pkl")
le    = joblib.load("label_encoder.pkl")

def predict(addresses: list[str]) -> list[str]:
    cleaned = [clean(a) for a in addresses]
    lengths = csr_matrix(np.log1p([len(a) for a in addresses]).reshape(-1, 1))
    X = hstack([vecs["word"].transform(cleaned),
                vecs["char"].transform(cleaned), lengths])
    return le.inverse_transform(model.predict(X)).tolist()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--file":
        df = pd.read_excel(sys.argv[2])
        df["predicted_category"] = predict(df["property_address"].tolist())
        out = sys.argv[2].replace(".csv", "_predictions.csv")
        df.to_csv(out, index=False)
        print(f"Saved predictions to {out}")
    else:
        addr = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Address: ")
        print(predict([addr])[0])