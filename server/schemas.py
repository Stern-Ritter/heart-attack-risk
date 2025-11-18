from pydantic import BaseModel


class HealthCheckResponse(BaseModel):
    """
    Модель ответа для endpoint проверки работоспособности API.

    Attributes:
        status (str): Статус работы API. Обычно 'ok' или 'error'.
        threshold (float): Текущий порог классификации, используемый моделью.
        model_loaded (bool): Флаг, указывающий на успешную загрузку ML-модели.
    """
    status: str
    threshold: float
    model_loaded: bool


class Predict(BaseModel):
    """
    Модель для представления предсказания риска сердечного приступа для одного пациента.

    Attributes:
        id (int): Уникальный идентификатор пациента.
        prediction (int): Результат предсказания модели (0 или 1).
    """
    id: int
    prediction: int


class PredictResponse(BaseModel):
    """
    Модель ответа для endpoint предсказаний риска сердечного приступа.

    Содержит статус выполнения и список предсказаний для всех переданных пациентов.

    Attributes:
        status (str): Статус выполнения предсказания ('success' или 'error').
        predictions (list[Predict]): Список объектов Predict с результатами предсказаний.
    """
    status: str
    predictions: list[Predict]
