'''
This code has the training script for the model.
'''
import pandas as pd
from preprocess import clean
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from scipy.sparse import hstack
from sklearn.metrics import f1_score, accuracy_score

# Load the dataset
excel1 = pd.read_excel("task_dataset.xlsx", sheet_name= None)
train = excel1["training_dataset"]
val = excel1["validation_dataset"]

# Removes Noise and Standradizes the text
train["text"] = train["property_address"].apply(clean)
val["text"] = val["property_address"].apply(clean)


# Vectorization
# Word Level
vectorizer_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000,
                           sublinear_tf=True, analyzer="word")
# Character Level 
vectorizer_char = TfidfVectorizer(ngram_range=(3, 5), min_df=3, max_features=20000,
                            sublinear_tf=True, analyzer="char_wb")

# Hybrid Representation of both the vectorizers
X_train = hstack([vectorizer_word.fit_transform(train["text"]),
                  vectorizer_char.fit_transform(train["text"])])
X_val   = hstack([vectorizer_word.transform(val["text"]),
                  vectorizer_char.transform(val["text"])])

# Labelling
le = LabelEncoder()   
y_train = le.fit_transform(train["categories"])
y_val = le.transform(val["categories"])

#Training the model
model = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", max_iter=10000), method="sigmoid", cv=5)
model.fit(X_train, y_train)

# Evaluation 
predict = model.predict(X_val)
accuracy = accuracy_score(y_val, predict)
f1_score = f1_score(y_val, predict, average="macro")
print(f"Validation Accuracy: {accuracy:.4f}")
print(f"Validation F1 Score: {f1_score:.4f}")
