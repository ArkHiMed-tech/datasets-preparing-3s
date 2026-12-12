"""Тесты модели: инженерия признаков, формат предсказаний, загрузка артефакта."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments.model_pipeline import NotebookFeatureEngineer, create_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes.csv"

ENGINEERED = ["BMI_Category", "Age_Group", "Glucose_High", "Glucose_BMI",
              "Insulin_Glucose_Ratio", "Pregnancies_per_Age"]


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def test_feature_engineering_adds_columns(frame: pd.DataFrame) -> None:
    features = frame.drop(columns=["Outcome"]).head(50)
    transformed = NotebookFeatureEngineer().fit_transform(features)
    for column in ENGINEERED:
        assert column in transformed.columns, f"нет признака {column}"
    assert len(transformed) == len(features)


def test_predictions_format(frame: pd.DataFrame) -> None:
    model = create_pipeline(random_seed=7, n_estimators=30, max_depth=3)
    train = frame.iloc[:120]
    test = frame.iloc[120:150]
    model.fit(train.drop(columns=["Outcome"]), train["Outcome"])

    labels = model.predict(test.drop(columns=["Outcome"]))
    probability = model.predict_proba(test.drop(columns=["Outcome"]))[:, 1]

    assert labels.shape == (len(test),)
    assert set(np.unique(labels)).issubset({0, 1})
    assert np.all((probability >= 0) & (probability <= 1))


def test_model_handles_zero_insulin(frame: pd.DataFrame) -> None:
    rows = frame[frame["Insulin"] == 0].head(5).drop(columns=["Outcome"])
    if rows.empty:
        pytest.skip("в данных нет нулевого инсулина")
    model = create_pipeline(random_seed=7, n_estimators=20)
    model.fit(frame.drop(columns=["Outcome"]).head(100), frame["Outcome"].head(100))
    probability = model.predict_proba(rows)[:, 1]
    assert np.all(np.isfinite(probability))
