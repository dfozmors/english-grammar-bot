"""
Управление состоянием пользователей
Хранит выбранные модели и режимы поиска для каждого пользователя
"""

from typing import Dict, Literal

# Хранилище выбранных моделей для каждого пользователя
# {user_id: "gemma" или "qwen"}
_user_models: Dict[int, str] = {}

# Хранилище режимов поиска для каждого пользователя
# {user_id: "rag" или "topic_based"}
_user_search_modes: Dict[int, Literal["rag", "topic_based"]] = {}


def get_user_model(user_id: int) -> str:
    """
    Получить выбранную модель пользователя или вернуть gemma по умолчанию
    
    Args:
        user_id: ID пользователя Telegram
        
    Returns:
        Имя модели ("gemma" или "qwen")
    """
    return _user_models.get(user_id, "gemma")


def set_user_model(user_id: int, model: str):
    """
    Сохранить выбранную модель пользователя
    
    Args:
        user_id: ID пользователя Telegram
        model: Имя модели ("gemma" или "qwen")
    """
    _user_models[user_id] = model
    print(f"Пользователь {user_id} выбрал модель: {model}")


def get_user_search_mode(user_id: int) -> Literal["rag", "topic_based"]:
    """
    Получить режим поиска пользователя или вернуть "topic_based" по умолчанию
    
    Args:
        user_id: ID пользователя Telegram
        
    Returns:
        Режим поиска ("rag" или "topic_based")
    """
    return _user_search_modes.get(user_id, "topic_based")


def set_user_search_mode(user_id: int, mode: Literal["rag", "topic_based"]):
    """
    Сохранить режим поиска пользователя
    
    Args:
        user_id: ID пользователя Telegram
        mode: Режим поиска ("rag" или "topic_based")
    """
    _user_search_modes[user_id] = mode
    print(f"Пользователь {user_id} выбрал режим поиска: {mode}")

