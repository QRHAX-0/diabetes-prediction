import mlflow
import structlog
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from diabetes_prediction import config
from diabetes_prediction.data import clean_data, load_data
from diabetes_prediction.logger import configure_logging

log = structlog.get_logger()


def split_data(df):
    return train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def to_dicts(df):
    return df[config.FEATURES].to_dict(orient="records")


def train_model(df_train, model):
    pipeline = make_pipeline(
        DictVectorizer(sparse=False),
        SimpleImputer(strategy="median"),
        model,
    )
    pipeline.fit(to_dicts(df_train), df_train[config.TARGET].values)
    return pipeline


def evaluate(pipeline, df_val):
    y_val = df_val[config.TARGET].values
    y_pred = pipeline.predict_proba(to_dicts(df_val))[:, 1]
    decision = (y_pred >= config.THRESHOLD).astype(int)
    return {
        "accuracy": float(accuracy_score(y_val, decision)),
        "precision": float(precision_score(y_val, decision)),
        "recall": float(recall_score(y_val, decision)),
        "f1": float(f1_score(y_val, decision)),
    }


def run_experiment(df_train, df_val, model, params):
    with mlflow.start_run():
        pipeline = train_model(df_train, model)
        metrics = evaluate(pipeline, df_val)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            # Types that skops does not trust by default (we created them ourselves)
            skops_trusted_types=["sklearn.tree._tree.Tree", "numpy.dtype"],
        )
    log.info("run_logged", **params, **{k: round(v, 4) for k, v in metrics.items()})


def build_models():
    """Every model we want to compare, with the settings we log for it."""
    for C in config.C_VALUES:
        model = LogisticRegression(solver="liblinear", C=C)
        yield model, {"model": "logistic_regression", "C": C}

    for max_depth in config.MAX_DEPTHS:
        model = DecisionTreeClassifier(
            max_depth=max_depth, random_state=config.RANDOM_STATE
        )
        yield model, {"model": "decision_tree", "max_depth": max_depth}

    for max_depth in config.MAX_DEPTHS:
        model = RandomForestClassifier(
            n_estimators=config.N_ESTIMATORS,
            max_depth=max_depth,
            random_state=config.RANDOM_STATE,
        )
        yield model, {"model": "random_forest", "max_depth": max_depth}


def main():
    configure_logging()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    df = clean_data(load_data())
    df_train, df_val = split_data(df)
    log.info("data_split", train_rows=len(df_train), val_rows=len(df_val))

    for model, params in build_models():
        run_experiment(df_train, df_val, model, params)
