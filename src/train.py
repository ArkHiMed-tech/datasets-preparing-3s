"""Обучение модели диабета по конфигурации из YAML с логированием в MLflow.

Запуск:
    python -m src.train --config config/params.yaml
    python -m src.train --config config/exp2.yaml --run-name exp2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.model_pipeline import create_pipeline  # noqa: E402

LOGGER = logging.getLogger("diabetes.train")
REQUIRED_SECTIONS = ("data", "model", "logging", "mlflow")
REQUIRED_MODEL_KEYS = ("name", "learning_rate", "n_estimators", "max_depth",
                       "num_leaves", "min_child_samples")


def setup_logging(config: dict) -> None:
    level = getattr(logging, str(config["logging"].get("level", "INFO")).upper(),
                    logging.INFO)
    log_path = PROJECT_ROOT / config["logging"]["file"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8"),
                  logging.StreamHandler()],
        force=True,
    )


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"конфигурация не найдена: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise KeyError(f"в конфигурации нет разделов: {missing}")
    absent = [key for key in REQUIRED_MODEL_KEYS if key not in config["model"]]
    if absent:
        raise KeyError(f"в разделе model нет ключей: {absent}")
    return config


def load_dataset(config: dict) -> pd.DataFrame:
    data_path = PROJECT_ROOT / config["data"]["path"]
    frame = pd.read_csv(data_path)
    LOGGER.info("данные загружены: %s, строк %d, столбцов %d",
                data_path.relative_to(PROJECT_ROOT), len(frame), frame.shape[1])
    target = config["data"]["target"]
    if target not in frame.columns:
        raise KeyError(f"в данных нет целевой переменной {target}")
    zero_insulin = int((frame["Insulin"] == 0).sum())
    if zero_insulin:
        LOGGER.warning("нулевой инсулин у %d строк: пайплайн переведёт их в пропуски",
                       zero_insulin)
    return frame


def evaluate(model, features: pd.DataFrame, target: pd.Series) -> dict:
    predicted = model.predict(features)
    probability = model.predict_proba(features)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(target, probability)),
        "f1": float(f1_score(target, predicted)),
        "accuracy": float(accuracy_score(target, predicted)),
        "precision": float(precision_score(target, predicted)),
        "recall": float(recall_score(target, predicted)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение модели диабета")
    parser.add_argument("--config", default="config/params.yaml")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    try:
        config = load_config(PROJECT_ROOT / args.config)
    except (FileNotFoundError, KeyError) as error:
        log_path = PROJECT_ROOT / "results" / "logs" / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.ERROR,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8")],
            force=True,
        )
        LOGGER.error("не удалось прочитать конфигурацию: %s", error)
        return 2

    setup_logging(config)
    LOGGER.info("конфигурация: %s", args.config)

    frame = load_dataset(config)
    target_column = config["data"]["target"]
    features = frame.drop(columns=[target_column])
    target = frame[target_column]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_seed"],
        stratify=target,
    )
    LOGGER.info("разбиение: обучение %d, тест %d", len(train_x), len(test_x))

    model_params = config["model"]
    if model_params["name"] != "lightgbm":
        LOGGER.error("неизвестная модель: %s", model_params["name"])
        return 2

    pipeline = create_pipeline(
        random_seed=config["data"]["random_seed"],
        learning_rate=float(model_params["learning_rate"]),
        n_estimators=int(model_params["n_estimators"]),
        max_depth=int(model_params["max_depth"]),
        num_leaves=int(model_params["num_leaves"]),
        min_child_samples=int(model_params["min_child_samples"]),
    )
    pipeline.fit(train_x, train_y)
    LOGGER.info("модель обучена")

    metrics = evaluate(pipeline, test_x, test_y)
    LOGGER.info("метрики: %s", {key: round(value, 4) for key, value in metrics.items()})

    tracking_uri = config["mlflow"]["tracking_uri"]
    if tracking_uri.startswith("sqlite:///"):
        database = PROJECT_ROOT / tracking_uri.removeprefix("sqlite:///")
        database.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{database}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = config["mlflow"]["experiment"]
    client = MlflowClient()
    if client.get_experiment_by_name(experiment_name) is None:
        artifacts = PROJECT_ROOT / config["mlflow"]["artifact_location"]
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment_name, artifact_location=str(artifacts))
    mlflow.set_experiment(experiment_name)
    run_name = args.run_name or Path(args.config).stem
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({f"model.{key}": value for key, value in model_params.items()})
        mlflow.log_params({"data.test_size": config["data"]["test_size"],
                           "data.random_seed": config["data"]["random_seed"],
                           "data.path": config["data"]["path"]})
        mlflow.log_metrics(metrics)
        mlflow.log_text((PROJECT_ROOT / args.config).read_text(encoding="utf-8"),
                        "params.yaml")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / f"diabetes_{run_name}.joblib"
    joblib.dump(pipeline, model_path)
    metrics_path = PROJECT_ROOT / "results" / f"metrics_{run_name}.json"
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(
        json.dumps({"run": run_name, "config": args.config, "metrics": metrics},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("модель сохранена: %s", model_path.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
