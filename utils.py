"""
Утилиты для Telegram бота
"""

import requests
from typing import List
from config import API_URL, MAX_MESSAGE_LENGTH


def split_message(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> List[str]:
    """
    Разбивает текст на части по абзацам, если он превышает max_length.
    Telegram ограничение: 4096 символов на сообщение.
    
    Args:
        text: Текст для разбиения
        max_length: Максимальная длина одной части
        
    Returns:
        Список частей текста
    """
    if len(text) <= max_length:
        return [text]
    
    parts = []
    paragraphs = text.split('\n\n')  # Разделяем по двойным переносам (абзацы)
    
    current_part = ""
    for paragraph in paragraphs:
        # Если добавление абзаца не превысит лимит
        if len(current_part) + len(paragraph) + 2 <= max_length:
            if current_part:
                current_part += "\n\n" + paragraph
            else:
                current_part = paragraph
        else:
            # Сохраняем текущую часть и начинаем новую
            if current_part:
                parts.append(current_part)
            # Если один абзац слишком длинный, разбиваем его по предложениям
            if len(paragraph) > max_length:
                sentences = paragraph.split('. ')
                temp_part = ""
                for sentence in sentences:
                    if len(temp_part) + len(sentence) + 2 <= max_length:
                        if temp_part:
                            temp_part += ". " + sentence
                        else:
                            temp_part = sentence
                    else:
                        if temp_part:
                            parts.append(temp_part)
                        temp_part = sentence
                if temp_part:
                    current_part = temp_part
            else:
                current_part = paragraph
    
    if current_part:
        parts.append(current_part)
    
    return parts if parts else [text[:max_length]]


def check_api_health_sync() -> bool:
    """
    Синхронная проверка доступности API перед запуском бота
    
    Returns:
        True если API доступен, False иначе
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=5.0)
        if response.status_code == 200:
            print("API сервис доступен")
            return True
        else:
            print(f"ПРЕДУПРЕЖДЕНИЕ: API сервис вернул статус {response.status_code}")
            return False
    except Exception as e:
        print(f"ОШИБКА: API сервис недоступен: {e}")
        return False

