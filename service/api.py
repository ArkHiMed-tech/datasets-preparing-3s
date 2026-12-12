"""FastAPI-сервис оценки риска диабета.

Модель загружается один раз при старте приложения; параметры берутся из
переменных окружения MODEL_PATH, RISK_THRESHOLD и LOG_LEVEL.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from service.schemas import Health, PatientFeatures, Prediction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "diabetes_exp2_v2.joblib"))
RISK_THRESHOLD = float(os.getenv("RISK_THRESHOLD", "0.5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("diabetes.api")
STATE: dict = {"model": None, "started": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    LOGGER.info("запуск сервиса, модель: %s", MODEL_PATH)
    if not MODEL_PATH.exists():
        LOGGER.error("файл модели не найден: %s", MODEL_PATH)
        raise RuntimeError(f"модель не найдена: {MODEL_PATH}")
    STATE["model"] = joblib.load(MODEL_PATH)
    LOGGER.info("модель загружена, порог решения %.2f", RISK_THRESHOLD)
    yield
    STATE["model"] = None
    LOGGER.info("сервис остановлен")


app = FastAPI(
    title="Diabetes risk service",
    version="1.0.0",
    description="Оценка риска диабета 2-го типа по клиническим признакам",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, error: RequestValidationError):
    LOGGER.warning("некорректный запрос %s: %s", request.url.path, error.errors())
    return JSONResponse(status_code=422,
                        content={"detail": "проверьте типы и диапазоны признаков",
                                 "errors": error.errors()})


@app.get("/health", response_model=Health, summary="Состояние сервиса")
def health() -> Health:
    model = STATE["model"]
    if model is None:
        LOGGER.error("запрос /health при незагруженной модели")
        raise HTTPException(status_code=503, detail="модель не загружена")
    return Health(
        status="ok",
        model_loaded=True,
        model_version=MODEL_PATH.name,
        uptime_seconds=round(time.time() - STATE["started"], 1),
    )


@app.post("/predict", response_model=Prediction, summary="Оценка риска диабета")
def predict(features: PatientFeatures) -> Prediction:
    model = STATE["model"]
    if model is None:
        LOGGER.error("запрос /predict при незагруженной модели")
        raise HTTPException(status_code=503, detail="модель не загружена")

    row = pd.DataFrame([features.model_dump()])[FEATURES]
    try:
        probability = float(model.predict_proba(row)[0, 1])
    except Exception as error:  # noqa: BLE001
        LOGGER.error("ошибка предсказания: %s", error)
        raise HTTPException(status_code=500, detail="модель не смогла обработать запрос") from error

    label = int(probability >= RISK_THRESHOLD)
    LOGGER.info("предсказание: risk=%.4f, label=%d", probability, label)
    return Prediction(risk=round(probability, 4), label=label,
                      threshold=RISK_THRESHOLD, model_version=MODEL_PATH.name)
