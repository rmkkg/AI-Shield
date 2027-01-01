
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("AI SHIELD: Message AI Training Started")

# 1. Load dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    names=["label", "message"],
    encoding="utf-8"
)

print("\nDataset Loaded Successfully!")
print("Total Messages:", len(data))

# 2. Check dataset
print("\nMessage Categories:")
print(data["label"].value_counts())

# 3. Convert labels
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

# Remove invalid rows
data = data.dropna(subset=["label", "message"])

X = data["message"]
y = data["label"].astype(int)

# 4. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))

# 5. Create AI model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
   ("classifier", LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=1.0
))
])

# 6. Train AI
print("\nTraining AI Model...")
model.fit(X_train, y_train)

# 7. Test AI
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== AI RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Spam"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Save trained model
joblib.dump(model, "message_model.pkl")

print("\nModel Saved Successfully!")
print("File: message_model.pkl")
print("\nAI SHIELD TRAINING COMPLETED!")
