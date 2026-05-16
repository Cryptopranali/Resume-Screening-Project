from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# FastAPI app
app = FastAPI()

# Input schema
class ResumeInput(BaseModel):
    resume_text: str

# Home route
@app.get("/")
def home():
    return {"message": "Resume Screening API Running"}

# Prediction route
@app.post("/predict")
def predict(data: ResumeInput):

    text = [data.resume_text]

    vectorized_text = vectorizer.transform(text)

    prediction = model.predict(vectorized_text)[0]

    result = "Suitable Candidate" if prediction == 1 else "Not Suitable"

    return {
        "prediction": result
    }