# Diabetes dataset preparation

Проект выполняет подготовку и демонстрацию данных для обучения модели классификации диабета. Он использует относительные пути и позволяет запускать подготовку, обучение и проверку с помощью `uv` и Bash.

## Краткое описание проекта

Проект очищает и преобразует датасет диабета, обучает модель LightGBM через пайплайн с препроцессинговыми шагами, сохраняет модель и выполняет валидацию на отдельных метриках. Для каждого запуска результаты validation сохраняются в каталоге `results/experiments/`.

## Требования к окружению

- Python `>=3.10,<3.11`.
- `uv` для создания и запуска окружения.
- На Linux и WSL для установки `uv` используйте официальный скрипт установки:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- На Windows можно установить `uv` через Winget:

  ```powershell
  winget install --id=astral-sh.uv -e
  ```

## Установка зависимостей

Из корня проекта выполните:

```bash
uv sync --locked
```

Команда создаёт окружение из `pyproject.toml` и `uv.lock`. При необходимости окружение можно пересоздать:

```bash
uv sync --reinstall --locked
```

## Запуск проекта

Подготовьте данные, обучите модель и выполните валидацию:

```bash
uv run python src/experiments/prepare_datasets.py \
  --model-name diabetes_best_model_pipeline \
  --data-path data/raw \
  --random-seed 42 \
  --epochs 100 \
  --output-dir .

uv run python src/experiments/validate_pipeline.py \
  --model-name diabetes_best_model_pipeline \
  --output-dir .
```

Для автоматического запуска обоих этапов используйте Bash-скрипт:

```bash
bash scripts/run_project.sh
```

## Описание Bash-скрипта

Скрипт `scripts/run_project.sh` выполняет:

1. Проверку существования `pyproject.toml` и входного датасета.
2. Проверку корректности `--random-seed` и `--epochs`.
3. Поиск `uv` в текущем окружении или в Windows-путях WSL.
4. Синхронизацию зависимостей через `uv sync`.
5. Запуск `prepare_datasets.py` с параметрами модели, датасета, seed, количество эпох и каталогом вывода.
6. Запуск `validate_pipeline.py` и сохранение метрик в `results/experiments/<model-name>/`.

Доступные параметры:

```text
--model-name NAME
--data-path PATH
--random-seed INTEGER
--epochs INTEGER
--output-dir PATH
-h, --help
```

Например:

```bash
bash scripts/run_project.sh \
  --model-name diabetes_best_model_pipeline \
  --data-path data/raw \
  --random-seed 42 \
  --epochs 100 \
  --output-dir .
```

## Структура проекта

- `src/`: исходный код приложения и экспериментальных скриптов.
- `src/notebooks/`: Jupyter-ноутбук с подготовкой, обучением и проверкой модели.
- `src/experiments/`: воспроизводимые скрипты подготовки и экспериментов.
- `data/raw/`: исходные CSV-файлы.
- `data/processed/`: очищённый и преобразованный датасет.
- `models/`: сохранённые обученные модели.
- `results/experiments/`: журналы, результаты и временные метрики экспериментов.
- `config/`: конфигурационные и вспомогательные файлы.

## Запуск в Linux с uv

1. Установите `uv` и синхронизируйте окружение:

   ```bash
   uv sync
   ```

2. Подготовьте данные:

   ```bash
   uv run python src/experiments/prepare_datasets.py
   ```

3. Запустите web-приложение:

   ```bash
   uv run streamlit run src/app.py
   ```

4. Для запуска ноутбука откройте `src/notebooks/main.ipynb` в Jupyter Notebook или VS Code:

   ```bash
   uv run jupyter notebook
   ```

## Важные замечания

- Основной источник зависимостей — `pyproject.toml`.
- `uv.lock` фиксирует версии зависимостей и создаёт воспроизводимое окружение.
- `.venv` не отслеживается Git.
- `config/requirements.txt` и `config/.python-version` оставлены только для совместимости с существующими скриптами.
- Скрипт подготовки читает исходные CSV из `data/raw/` и сохраняет итоговый датасет в `data/processed/diabetes.csv`.
- Сохранённая модель записывается в `models/diabetes_best_model_pipeline.pkl`.
- При необходимости повторного запуска существующие исходные файлы не удаляются.

## Источники датасета

1. https://www.kaggle.com/datasets/johndasilva/diabetes
2. https://www.kaggle.com/datasets/ehababoelnaga/diabetes-dataset
3. https://www.kaggle.com/datasets/salihacur/diabetes
4. https://www.kaggle.com/datasets/mustafaoz158/diabetes
5. https://www.kaggle.com/datasets/arezalo/diabetes
6. https://www.kaggle.com/datasets/sztuanakurun/diabates
7. https://www.kaggle.com/datasets/fathyfathysahlool/diabetes
8. https://www.kaggle.com/datasets/figolm10/diabetes


## Воспроизводимость экспериментов

Версии данных ведутся в DVC, параметры обучения вынесены в YAML, результаты
пишутся в MLflow.

### Данные

```bash
git clone <repo> && cd datasets-preparing-3s
dvc pull                     # получить версию данных, зафиксированную в .dvc
dvc checkout data-v2         # переключиться на другую версию (если есть тег)
dvc diff HEAD~1              # сравнить данные текущего коммита с предыдущим
```

Файл `data/processed/diabetes.csv` исключён из Git, вместо него отслеживается
`data/processed/diabetes.csv.dvc` с хешем содержимого.

### Обучение

```bash
python -m src.train --config config/params.yaml --run-name exp1
python -m src.train --config config/exp2.yaml   --run-name exp2
python -m src.train --config config/exp3.yaml   --run-name exp3
```

Параметры (`learning_rate`, `n_estimators`, `max_depth`, `num_leaves`,
`min_child_samples`, `test_size`, `random_seed`) читаются из YAML, а не из кода.
Каждый запуск пишет параметры, метрики, копию конфига и модель в MLflow
(`mlruns/`), а также `models/diabetes_<run>.joblib` и `results/metrics_<run>.json`.

Просмотр экспериментов:

```bash
mlflow ui --backend-store-uri mlruns
```

### Логирование и качество кода

```bash
python -m src.train --config config/params.yaml   # пишет results/logs/train.log
ruff check .                                      # статический анализ
pytest -q                                         # тесты данных и модели
```

## Сервис оценки риска (работа 3)

```bash
# локально
uvicorn service.api:app --port 8000
API_URL=http://localhost:8000 streamlit run service/ui.py --server.port 8501

# в контейнерах
docker compose build
docker compose up -d
docker compose ps
```

* API: http://localhost:8000/docs, эндпоинты `/health` и `/predict`.
* Интерфейс: http://localhost:8501.
* Переменные окружения: `MODEL_PATH`, `RISK_THRESHOLD`, `LOG_LEVEL`, `API_URL`.
* Модель в образе: `models/diabetes_exp2_v2.joblib` (ROC-AUC 0,85 на тесте).

Пример запроса:

```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"Pregnancies":6,"Glucose":148,"BloodPressure":72,"SkinThickness":35,"Insulin":169,"BMI":33.6,"DiabetesPedigreeFunction":0.627,"Age":50}'
```
