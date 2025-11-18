"""
Heart Attack Prediction

Данный пакет содержит FastAPI приложение для предсказания риска сердечного приступа.
"""

__version__ = "0.0.1"
__author__ = "Stern-Ritter"
__description__ = "Application woth ML model to predict heart attack risk"

from .main import app

__all__ = ['app']
