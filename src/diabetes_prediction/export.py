import shutil

import mlflow
import structlog

from diabetes_prediction import config
from diabetes_prediction.logger import configure_logging

log = structlog.get_logger()


def main():
    configure_logging()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    model_uri = f"models:/{config.MODEL_NAME}@{config.MODEL_ALIAS}"

    shutil.rmtree(config.MODEL_DIR, ignore_errors=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri, dst_path=str(config.MODEL_DIR)
    )
    log.info("model_exported", uri=model_uri, path=str(config.MODEL_DIR))
