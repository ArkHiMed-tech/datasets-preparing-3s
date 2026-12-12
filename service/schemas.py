"""Pydantic-схемы запроса и ответа сервиса оценки риска диабета."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    """Клинические признаки пациента с физиологическими ограничениями."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Pregnancies": 2,
                "Glucose": 138.0,
                "BloodPressure": 76.0,
                "SkinThickness": 28.0,
                "Insulin": 120.0,
                "BMI": 33.4,
                "DiabetesPedigreeFunction": 0.42,
                "Age": 45,
            }
        }
    )

    Pregnancies: int = Field(ge=0, le=20, description="Число беременностей")
    Glucose: float = Field(ge=40, le=250, description="Глюкоза плазмы, мг/дл")
    BloodPressure: float = Field(ge=30, le=200, description="Диастолическое давление, мм рт. ст.")
    SkinThickness: float = Field(ge=5, le=100, description="Толщина кожной складки, мм")
    Insulin: float = Field(ge=0, le=900, description="Инсулин, мкЕд/мл")
    BMI: float = Field(ge=10, le=70, description="Индекс массы тела, кг/м²")
    DiabetesPedigreeFunction: float = Field(
        ge=0, le=3, description="Наследственный индекс диабета"
    )
    Age: int = Field(ge=18, le=100, description="Возраст, полных лет")


class Prediction(BaseModel):
    """Ответ сервиса: вероятность, класс и порог решения."""

    risk: float = Field(ge=0, le=1, description="Вероятность диабета")
    label: int = Field(ge=0, le=1, description="Класс: 1 – высокий риск")
    threshold: float = Field(ge=0, le=1, description="Порог отсечения")
    model_version: str = Field(description="Имя файла модели")


class Health(BaseModel):
    """Состояние сервиса."""

    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
