"""Streamlit-интерфейс: ввод признаков и запрос к API по сети compose."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Риск диабета", page_icon="🩺", layout="centered")
st.title("Оценка риска диабета 2-го типа")
st.caption(f"Модель доступна через API: {API_URL}")

with st.sidebar:
    st.subheader("Состояние сервиса")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success(f"API отвечает, модель {health['model_version']}")
        st.write(f"работает {health['uptime_seconds']} с")
    except requests.RequestException as error:
        st.error(f"API недоступен: {error}")

with st.form("patient"):
    left, right = st.columns(2)
    pregnancies = left.number_input("Беременностей", 0, 20, 2)
    glucose = left.number_input("Глюкоза, мг/дл", 40.0, 250.0, 138.0, step=1.0)
    pressure = left.number_input("Давление, мм рт. ст.", 30.0, 200.0, 76.0, step=1.0)
    skin = left.number_input("Кожная складка, мм", 5.0, 100.0, 28.0, step=1.0)
    insulin = right.number_input("Инсулин, мкЕд/мл", 0.0, 900.0, 120.0, step=1.0)
    bmi = right.number_input("ИМТ, кг/м²", 10.0, 70.0, 33.4, step=0.1)
    pedigree = right.number_input("Наследственный индекс", 0.0, 3.0, 0.42, step=0.01)
    age = right.number_input("Возраст", 18, 100, 45)
    submitted = st.form_submit_button("Оценить риск")

if submitted:
    payload = {
        "Pregnancies": int(pregnancies),
        "Glucose": float(glucose),
        "BloodPressure": float(pressure),
        "SkinThickness": float(skin),
        "Insulin": float(insulin),
        "BMI": float(bmi),
        "DiabetesPedigreeFunction": float(pedigree),
        "Age": int(age),
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            result = response.json()
            st.metric("Вероятность диабета", f"{100 * result['risk']:.1f} %")
            st.progress(min(max(result["risk"], 0.0), 1.0))
            if result["label"] == 1:
                st.warning("Высокий риск: рекомендуется обследование")
            else:
                st.info("Риск ниже порога отсечения")
            st.caption(f"порог {result['threshold']}, модель {result['model_version']}")
        else:
            st.error(f"API вернул {response.status_code}: {response.text}")
    except requests.RequestException as error:
        st.error(f"не удалось обратиться к API: {error}")
