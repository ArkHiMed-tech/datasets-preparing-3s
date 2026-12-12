"""Тесты данных: схема, целевая переменная, диапазоны значений."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes.csv"

EXPECTED_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]


def load_frame() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def test_dataset_schema() -> None:
    frame = load_frame()
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert len(frame) > 400, "выборка подозрительно маленькая"
    assert frame.isna().sum().sum() == 0, "в подготовленных данных не должно быть пропусков"


def test_target_is_binary() -> None:
    target = load_frame()["Outcome"]
    assert set(target.unique()) == {0, 1}
    assert 0.2 < target.mean() < 0.5, "доля положительных должна быть умеренной"


def test_physiological_ranges() -> None:
    frame = load_frame()
    assert frame["Age"].between(18, 100).all()
    assert frame["BMI"].between(10, 70).all()
    assert frame["Glucose"].between(40, 250).all()
