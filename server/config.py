from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Класс настроек приложения для предсказания риска сердечного приступа.

    Наследуется от BaseSettings из библиотеки Pydantic, что позволяет
    загружать настройки из переменных окружения и файла .env.

    Attributes:
        API_TITLE (str): Название API. По умолчанию 'Heart Attack Prediction API'.
        API_DESCRIPTION (str): Описание API. По умолчанию 'Application woth ML model to predict heart attack risk'.
        API_VERSION (str): Версия API. По умолчанию '0.0.1'.

        MODEL_PATH (str): Путь к файлу обученной ML-модели. По умолчанию './model/heart_attack_model.pkl'.
        MODEL_PREPROCESSING_PIPELINE_PATH (str): Путь к пайплайну предобработки данных. По умолчанию './model/preprocessing_pipeline.pkl'.
        MODEL_REQUIRED_FEATURES_PATH (str): Путь к списку требуемых признаков модели. По умолчанию './model/feature_names.pkl'.
        MODEL_OPTIMAL_THRESHOLD_PATH (str): Путь к файлу с оптимальным порогом классификации. По умолчанию './model/optimal_threshold.pkl'.

        DEFAULT_THRESHOLD (float): Порог по умолчанию для бинарной классификации. По умолчанию 0.50.

        APP_HOST (str): Хост для запуска приложения. По умолчанию '0.0.0.0'.
        APP_PORT (int): Порт для запуска приложения. По умолчанию 8080.

    Example:
        >>> from settings import settings
        >>> print(settings.APP_HOST)
        '0.0.0.0'

        # Переопределение через .env файл:
        # APP_PORT=9000
        # MODEL_PATH=/custom/path/model.pkl
    """

    API_TITLE: str = 'Heart Attack Prediction API'
    API_DESCRIPTION: str = 'Application woth ML model to predict heart attack risk'
    API_VERSION: str = '0.0.1'

    MODEL_PATH: str = './model/heart_attack_model.pkl'
    MODEL_PREPROCESSING_PIPELINE_PATH: str = './model/preprocessing_pipeline.pkl'
    MODEL_REQUIRED_FEATURES_PATH: str = './model/feature_names.pkl'
    MODEL_OPTIMAL_THRESHOLD_PATH: str = './model/optimal_threshold.pkl'

    DEFAULT_THRESHOLD: float = 0.50

    APP_HOST: str = '0.0.0.0'
    APP_PORT: int = 8000

    class Config:
        """
        Конфигурация Pydantic для загрузки настроек.

        Attributes:
            env_file (str): Путь к файлу .env для загрузки переменных окружения.
                           По умолчанию '.env' в корневой директории проекта.
        """
        env_file = ".env"


settings = Settings()
"""Глобальный экземпляр настроек приложения.

Используется для доступа к настройкам из других модулей приложения.
Все параметры могут быть переопределены через переменные окружения или файл .env.

Example:
    >>> from settings import settings
    >>> settings.APP_PORT
    8000
    
    >>> settings.MODEL_PATH
    './model/heart_attack_model.pkl'
"""
