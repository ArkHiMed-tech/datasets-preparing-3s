import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ZeroToNanTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for column in ("Glucose", "BloodPressure", "SkinThickness", "BMI"):
            if column in X.columns:
                X[column] = X[column].replace(0, np.nan)
        return X


class NotebookFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["BMI_Category"] = pd.cut(
            X["BMI"], bins=[-np.inf, 18.5, 25, 30, np.inf], labels=[0, 1, 2, 3]
        ).cat.codes
        X["Age_Group"] = pd.cut(
            X["Age"], bins=[-np.inf, 30, 40, 50, np.inf], labels=[0, 1, 2, 3]
        ).cat.codes
        X["Glucose_High"] = (X["Glucose"] >= 140).astype(int)
        X["Glucose_BMI"] = X["Glucose"] * X["BMI"]
        X["Insulin_Glucose_Ratio"] = X["Insulin"] / (X["Glucose"] + 1e-6)
        X["Pregnancies_per_Age"] = X["Pregnancies"] / (X["Age"] + 1e-6)
        return X


def create_pipeline(
    random_seed: int = 42,
    epochs: int = 100,
    learning_rate: float = 0.05,
    n_estimators: int | None = None,
    max_depth: int = 3,
    num_leaves: int = 31,
    min_child_samples: int = 20,
):
    """Собирает пайплайн; параметры LightGBM приходят из YAML-конфига."""
    trees = n_estimators if n_estimators is not None else epochs
    return Pipeline(
        steps=[
            ("zero_to_nan", ZeroToNanTransformer()),
            ("feature_engineer", NotebookFeatureEngineer()),
            ("imputer", KNNImputer(n_neighbors=5)),
            ("scaler", StandardScaler()),
            (
                "model",
                LGBMClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    num_leaves=num_leaves,
                    min_child_samples=min_child_samples,
                    n_estimators=trees,
                    random_state=random_seed,
                    verbose=-1,
                ),
            ),
        ]
    )
