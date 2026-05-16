import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
import mlflow
import mlflow.sklearn

# Load dataset
df = pd.read_csv("dataset.csv")

X = df["resume_text"]
y = df["label"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Start MLFlow
mlflow.start_run()

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Log to MLFlow
mlflow.log_metric("accuracy", accuracy)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Log model
mlflow.sklearn.log_model(model, "resume-screening-model")

mlflow.end_run()

print("Model Trained Successfully")