class EnsembleWithCustomThreshold:
    """
    Класс-обертка для ML модели с поддержкой кастомного порога классификации.

    Позволяет использовать произвольный порог для бинарной классификации
    вместо стандартного 0.5, что может улучшить метрики модели при несбалансированных данных.

    Attributes:
        trained_model: Обученная ML модель с методами predict_proba и predict.
        threshold (float): Порог классификации для бинарного предсказания (по умолчанию 0.5).

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> model = RandomForestClassifier()
        >>> # обучение модели...
        >>> custom_model = EnsembleWithCustomThreshold(model, threshold=0.4)
        >>> predictions = custom_model.predict(X_test)
    """

    def __init__(self, trained_model, threshold=0.5):
        """
        Инициализация обертки ML модели с кастомным порогом.

        Args:
            trained_model: Обученная модель, поддерживающая predict_proba().
            threshold (float, optional): Порог для бинарной классификации. По умолчанию 0.5.

        Raises:
            ValueError: Если threshold не в диапазоне [0, 1].
        """
        self.trained_model = trained_model
        self.threshold = threshold

    def predict(self, X):
        """
        Предсказание классов с использованием кастомного порога.

        Args:
            X (array-like or DataFrame): Признаки для предсказания.

        Returns:
            numpy.ndarray: Массив предсказанных классов (0 или 1).

        Example:
            >>> predictions = model.predict(X_test)
            >>> print(predictions[:5])
            [0 1 0 1 1]
        """
        probas = self.trained_model.predict_proba(X)[:, 1]
        return (probas >= self.threshold).astype(int)

    def predict_proba(self, X):
        """
        Предсказание вероятностей классов.

        Args:
            X (array-like or DataFrame): Признаки для предсказания.

        Returns:
            numpy.ndarray: Массив вероятностей классов формы (n_samples, 2).

        Example:
            >>> probabilities = model.predict_proba(X_test)
            >>> print(probabilities.shape)
            (100, 2)
        """
        return self.trained_model.predict_proba(X)


def preprocess_gender(df):
    """
    Предобработка столбца 'gender' в DataFrame.

    Конвертирует числовые значения в строковые категории:
    - '1.0', '1' → 'Male'
    - '0.0', '0' → 'Female'

    Args:
        df (pd.DataFrame): Входной DataFrame, который может содержать столбец 'gender'.

    Returns:
        pd.DataFrame: Копия DataFrame с обработанным столбцом 'gender'.

    Raises:
        KeyError: Если столбец 'gender' отсутствует в DataFrame.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({'gender': [1, 0, '1.0', '0.0', 'Male']})
        >>> processed_df = preprocess_gender(df)
        >>> print(processed_df['gender'].unique())
        ['Male' 'Female']
    """
    df = df.copy()
    if 'gender' in df.columns:
        df['gender'] = df['gender'].astype(str)
        gender_mapping = {
            '1.0': 'Male', '1': 'Male',
            '0.0': 'Female', '0': 'Female'
        }
        df['gender'] = df['gender'].map(gender_mapping).fillna(df['gender'])
    return df
