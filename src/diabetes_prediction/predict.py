import mlflow
import numpy as np
import structlog

from diabetes_prediction import config
from diabetes_prediction.logger import configure_logging
from diabetes_prediction.schemas import Patient

log = structlog.get_logger()


def load_model(path=config.MODEL_DIR):
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `uv run export` first.")
    log.info("loading_model", path=str(path))
    return mlflow.sklearn.load_model(str(path))


def predict(model, patient: Patient) -> float:
    # A null value becomes NaN, and the pipeline fills it with the median
    patient_dict = {
        name: np.nan if value is None else value
        for name, value in patient.model_dump().items()
    }
    return float(model.predict_proba([patient_dict])[0, 1])


def main():
    configure_logging()
    model = load_model()
    patient = Patient(
        pregnancies=6,
        glucose=148,
        bloodpressure=72,
        skinthickness=35,
        insulin=None,
        bmi=33.6,
        diabetespedigreefunction=0.627,
        age=50,
    )
    probability = predict(model, patient)
    log.info("prediction_made", diabetes_probability=round(probability, 4))
