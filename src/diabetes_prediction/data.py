import numpy as np
import pandas as pd
import structlog

from diabetes_prediction import config

log = structlog.get_logger()


def load_data(path=config.DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put diabetes.csv in the data/ folder."
        )
    df = pd.read_csv(path)
    log.info("data_loaded", rows=len(df), columns=df.shape[1])
    return df


def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # Mark impossible zeros as missing. They are filled inside the model
    # pipeline, using the training data only.
    columns = config.ZERO_AS_MISSING
    df[columns] = df[columns].replace(0, np.nan)

    log.info(
        "data_cleaned",
        rows=len(df),
        missing_values=int(df[columns].isnull().sum().sum()),
        diabetes_rate=round(float(df[config.TARGET].mean()), 3),
    )
    return df
