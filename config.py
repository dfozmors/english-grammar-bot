"""
Конфигурация Telegram бота
"""

import os
from pathlib import Path


# URL FastAPI сервиса
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Получение токена из переменной окружения или файла
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")

# Если токен не в переменной окружения, попробуем прочитать из файла
if not TELEGRAM_TOKEN:
    token_file = Path(__file__).parent / "telegram_token.txt"
    if token_file.exists():
        TELEGRAM_TOKEN = token_file.read_text(encoding="utf-8").strip()

# Таймаут для API запросов (в секундах)
API_TIMEOUT = 600.0  # 10 минут

# Максимальная длина сообщения Telegram
MAX_MESSAGE_LENGTH = 4096

# Параметры по умолчанию для генерации
DEFAULT_MODEL = "gemma"
DEFAULT_TOP_K = 3
DEFAULT_MAX_TOKENS = 1500

