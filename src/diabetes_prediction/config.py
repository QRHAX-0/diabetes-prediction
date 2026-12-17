from pathlib import Path

# Folders and files
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
MODEL_DIR = PROJECT_ROOT / "model"

# Columns (all of them are numerical)
TARGET = "outcome"
FEATURES = [
    "pregnancies", "glucose", "bloodpressure", "skinthickness",
    "insulin", "bmi", "diabetespedigreefunction", "age",
]
# A 0 in these columns is not a real measurement: it means "missing"
ZERO_AS_MISSING = ["glucose", "bloodpressure", "skinthickness", "insulin", "bmi"]

# Training settings
TEST_SIZE = 0.2
RANDOM_STATE = 42
THRESHOLD = 0.5
C_VALUES = [1.0, 0.1, 0.01]
MAX_DEPTHS = [3, 6, None]
N_ESTIMATORS = 200

# MLflow
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "diabetes-prediction"
MODEL_NAME = "diabetes-model"
MODEL_ALIAS = "champion"
