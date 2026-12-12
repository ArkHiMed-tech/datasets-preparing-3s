"""Версия данных v2: нулевой инсулин заменяется медианой своей группы Outcome.

Ноль в Insulin физиологически невозможен: это отсутствие измерения. В версии v1
нули остаются в файле и обрабатываются пайплайном, в версии v2 они заменены
медианой группы — так изменение версии данных видно в DVC.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes.csv"

frame = pd.read_csv(DATA_PATH)
frame["Insulin"] = frame["Insulin"].astype(float)
zeros = int((frame["Insulin"] == 0).sum())
medians = frame.groupby("Outcome")["Insulin"].median()
frame.loc[frame["Insulin"] == 0, "Insulin"] = frame.loc[
    frame["Insulin"] == 0, "Outcome"
].map(medians)

frame.to_csv(DATA_PATH, index=False)
print(f"заменено нулевых значений инсулина: {zeros}")
print("медианы по группам:", medians.round(1).to_dict())
print("строк:", len(frame), "| пропусков:", int(frame.isna().sum().sum()))
