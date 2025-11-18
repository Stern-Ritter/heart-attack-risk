from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd
import logging
from io import StringIO
import uvicorn

from server.ensemble import EnsembleWithCustomThreshold, preprocess_gender
from server.config import settings
from server.schemas import HealthCheckResponse, PredictResponse, Predict

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

"""
FastAPI приложение для предсказания риска сердечного приступа у пациента.

Модуль предоставляет REST API для:
- Загрузки CSV файлов с медицинскими данными
- Предсказания риска сердечного приступа с использованием ML-модели
- Проверки статуса работы приложения
"""

app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION
)

try:
    """
    Загрузка ML модели и связанных компонентов при старте приложения.

    Загружает:
    - Обученную ML-модель с кастомным порогом классификации
    - Пайплайн предобработки данных
    - Список требуемых признаков
    - Оптимальный порог классификации (если доступен)

    Raises:
        Exception: При ошибках загрузки файлов модели
    """
    model = EnsembleWithCustomThreshold(
        joblib.load(settings.MODEL_PATH),
        threshold=settings.DEFAULT_THRESHOLD
    )
    preprocessing_pipeline = joblib.load(
        settings.MODEL_PREPROCESSING_PIPELINE_PATH)
    required_features = joblib.load(settings.MODEL_REQUIRED_FEATURES_PATH)

    if settings.MODEL_OPTIMAL_THRESHOLD_PATH:
        optimal_threshold = joblib.load(settings.MODEL_OPTIMAL_THRESHOLD_PATH)
        model.threshold = optimal_threshold

except Exception as e:
    print(f"Error loading models: {e}")
    raise


@app.get("/", response_class=HTMLResponse)
async def main_page():
    """
    Главная страница приложения с HTML формой для загрузки CSV файлов.

    Returns:
        HTMLResponse: HTML страница с формой загрузки файлов.
    """
    return """
    <html>
        <head>
            <title>Heart Attack Prediction</title>
        </head>
        <body>
            <h1>Загрузите CSV-файл для предсказания риска сердечного приступа</h1>
            <form action="/predict" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept=".csv">
                <input type="submit" value="Предсказать">
            </form>
        </body>
    </html>
    """


@app.post("/predict", response_model=PredictResponse)
async def predict_page(file: UploadFile = File(...)):
    """
    Endpoint для обработки CSV файлов и получения предсказаний.

    Обрабатывает загруженный CSV файл, выполняет предобработку данных
    и возвращает предсказания модели для каждого наблюдения.

    Args:
        file (UploadFile): CSV файл с медицинскими данными для предсказания.

    Returns:
        PredictResponse: Объект с статусом выполнения и списком предсказаний.

    Raises:
        HTTPException: 400 - при некорректном формате файла или отсутствии признаков
        HTTPException: 500 - при ошибках загрузки модели или предсказания
    """
    if not file.filename.endswith('.csv'):
        log.error(f"Invalid file format: {file.filename}")
        raise HTTPException(
            400, detail="Invalid file format: upload only CSV files")

    is_model_loaded = model is not None
    is_preprocessing_pipeline_loaded = preprocessing_pipeline is not None
    is_required_features_loaded = required_features is not None
    if not (is_model_loaded and is_preprocessing_pipeline_loaded and is_required_features_loaded):
        log.error(
            f"ML model is loaded: {is_model_loaded}, preprocessing pipeline is loaded: {is_preprocessing_pipeline_loaded}, Features are loaded: {is_required_features_loaded}"
        )
        raise HTTPException(500, detail="ML model is not loaded")

    content = await file.read()

    try:
        content_str = content.decode('utf-8')
        data = pd.read_csv(StringIO(content_str))
        data.columns = data.columns.str.lower().str.replace(' ', '_')
        data = preprocess_gender(data)

    except Exception as e:
        log.error(f"Error reading CSV file: {file.filename}")
        raise HTTPException(
            400, detail=f"Error reading CSV file: {file.filename}")

    missing_features = set(required_features) - set(data.columns)
    if missing_features:
        log.error(f"Missing required features: {missing_features}")
        raise HTTPException(
            400, detail=f"Missing required features: {missing_features}")

    try:
        preprocessor = preprocessing_pipeline.named_steps['preprocessor']
        processed_data = preprocessor.transform(data[required_features])
        predictions = model.predict(processed_data)

        results = []

        for i, (idx, row) in enumerate(data.iterrows()):
            results.append(
                Predict(
                    id=int(row.get('id', idx)),
                    prediction=int(predictions[i])
                )
            )

        return PredictResponse(
            status="success",
            predictions=results
        )

    except Exception as e:
        log.error(f"Get predictions error: {e}")
        raise HTTPException(500, detail=f"Get predictions error: {e}")


@app.get("/health", response_model=HealthCheckResponse)
async def health__check():
    """
    Endpoint для проверки работоспособности приложения.

    Проверяет загружены ли ML-модель и необходимые компоненты,
    возвращает текущий статус и параметры системы.

    Returns:
        HealthCheckResponse: Объект с статусом работы, порогом модели и флагом загрузки ML-модели.
    """
    is_model_loaded = model is not None and preprocessing_pipeline is not None

    return HealthCheckResponse(
        status="healthy" if is_model_loaded else "degraded",
        threshold=model.threshold if model else settings.DEFAULT_THRESHOLD,
        model_loaded=is_model_loaded
    )


if __name__ == "__main__":
    """
    Точка входа для запуска приложения напрямую.

    Запускает Uvicorn сервер с конфигурацией из настроек.

    Example:
        python -m uvicorn server.main:app --reload
    """
    uvicorn.run(
        app,
        host=settings.APP_HOST,
        port=settings.APP_PORT
    )
