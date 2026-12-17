from fastapi import FastAPI

from diabetes_prediction import config
from diabetes_prediction.logger import configure_logging
from diabetes_prediction.predict import load_model, predict
from diabetes_prediction.schemas import Patient, Prediction

configure_logging()
model = load_model()

app = FastAPI(title="Diabetes prediction API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_diabetes(patient: Patient) -> Prediction:
    probability = predict(model, patient)
    return Prediction(
        diabetes_probability=round(probability, 4),
        diabetes=probability >= config.THRESHOLD,
    )
