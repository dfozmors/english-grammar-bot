"""
Сервис для классификации тем с помощью нейронной сети
Определяет релевантные темы из CSV файла на основе вопроса пользователя
"""

import re
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from model_service import ModelService


class TopicClassificationService:
    """Сервис для классификации тем на основе вопроса пользователя"""
    
    def __init__(self, model_service: ModelService, csv_path: Path):
        """
        Инициализация сервиса классификации тем
        
        Args:
            model_service: Сервис для работы с моделями
            csv_path: Путь к CSV файлу с темами
        
        Note:
            Для классификации тем всегда используется модель Qwen
        """
        self.model_service = model_service
        self.csv_path = csv_path
        self.classification_model = "qwen"  # Всегда используем Qwen для классификации
        
        # Загружаем темы из CSV
        print("Загрузка тем из CSV...")
        self.df = pd.read_csv(csv_path, encoding="utf-8")
        self.topics = self.df['title'].unique().tolist()
        print(f"Загружено тем: {len(self.topics)}")
        
        print("Topic Classification Service инициализирован")
    
    def _create_classification_prompt(self, question: str) -> str:
        """
        Создает промт для классификации тем
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Готовый промт
        """
        topics_text = "\n".join([f"{i+1}. {topic}" for i, topic in enumerate(self.topics)])
        
        prompt = f"""Ты эксперт по английской грамматике. Проанализируй вопрос пользователя и определи, какие темы из списка ниже наиболее релевантны для ответа на этот вопрос.

СПИСОК ВСЕХ ВОЗМОЖНЫХ ТЕМ:
{topics_text}

ИНСТРУКЦИЯ:
1. Выбери от 0 до 3 наиболее релевантных тем из списка выше
2. Укажи только названия тем через точку с запятой ;
3. Если ни одна тема не подходит, укажи "0"
4. Темы должны быть написаны строго как в списке
5. После указания тем ОСТАНОВИСЬ. Не пиши ничего больше.

Пример 1:
ВОПРОС: Когда нужно ставить артикль the
РЕЛЕВАНТНЫЕ ТЕМЫ:Определенный артикль в английском языке

Пример 2:
ВОПРОС: Объясни мне Present Simple
РЕЛЕВАНТНЫЕ ТЕМЫ:простое настоящее время в английском

Пример 3:
ВОПРОС: В чем разница между Present Simple и Past Simple
РЕЛЕВАНТНЫЕ ТЕМЫ:простое настоящее время в английском; простое прошедшее время в английском

ВОПРОС: {question}
РЕЛЕВАНТНЫЕ ТЕМЫ:"""
        
        return prompt
    
    def _parse_classification_answer(self, answer: str) -> List[str]:
        """
        Парсит ответ модели, извлекая темы с самого начала ответа.
        Разделяет темы по точке с запятой до первого пропуска (пустая строка или стоп-паттерн).
        
        Args:
            answer: Сырой ответ модели
            
        Returns:
            Список найденных тем
        """
        # Стоп-паттерны для остановки парсинга
        stop_patterns = [
            r'^РЕЛЕВАНТНЫЕ ТЕМЫ', 
            r'^ВОПРОС:', 
            r'^Пример',
            r'^Ответ:',
            r'^Write',  # Стоп на английском тексте
        ]
        
        # Берем начало ответа
        text_after = answer.strip()
        
        # Берем все до первого пропуска (пустая строка или стоп-паттерн)
        # Разделяем по строкам и берем все непустые строки до первой пустой или стоп-паттерна
        lines = text_after.split('\n')
        text_after = ""
        for line in lines:
            line = line.strip()
            # Если встретили пустую строку, останавливаемся
            if not line:
                break
            # Проверяем стоп-паттерны
            should_stop = False
            for stop_pattern in stop_patterns:
                if re.search(stop_pattern, line, re.IGNORECASE):
                    should_stop = True
                    break
            if should_stop:
                break
            # Добавляем строку к результату
            if text_after:
                text_after += " " + line
            else:
                text_after = line
        
        text_after = text_after.strip()
        
        # Обработка случая "0" (нет тем)
        if text_after == "0" or not text_after:
            return []
        
        # Разделяем по точке с запятой
        # Если точка с запятой есть - разделяем, если нет - это одна тема
        if ';' in text_after:
            topics = [t.strip() for t in text_after.split(';') if t.strip()]
        else:
            # Одна тема без точки с запятой
            topics = [text_after.strip()] if text_after.strip() else []
        
        # Фильтруем темы - оставляем только те, что содержат кириллицу (русские названия)
        topics = [t for t in topics if t and any('\u0400' <= c <= '\u04FF' for c in t)]
        
        return topics
    
    def classify_topics(self, question: str, max_tokens: int = 50) -> Tuple[List[str], str]:
        """
        Классифицирует темы на основе вопроса пользователя
        
        Args:
            question: Вопрос пользователя
            max_tokens: Максимальное количество токенов в ответе
            
        Returns:
            Кортеж (список тем, сырой ответ модели)
        """
        prompt = self._create_classification_prompt(question)
        
        # Генерация ответа через model_service
        # Используем низкую температуру для более детерминированного ответа
        answer = self.model_service.generate(
            prompt=prompt,
            model_name=self.classification_model,
            max_tokens=max_tokens,
            temperature=0.1,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1
        )
        
        # Парсим ответ
        parsed_topics = self._parse_classification_answer(answer)
        
        return parsed_topics, answer
    
    def search_in_csv(self, topic: str) -> Optional[Dict]:
        """
        Ищет тему в CSV файле
        
        Args:
            topic: Название темы
            
        Returns:
            Словарь с данными темы или None если не найдено
        """
        # Ищем точное совпадение в столбце title
        result = self.df[self.df['title'] == topic]
        
        if not result.empty:
            row = result.iloc[0]
            return {
                'title': row['title'],
                'text': row['text'],
                'url': row.get('url', '') if 'url' in row else ''
            }
        
        return None
    
    def health_check(self) -> Dict:
        """Проверка работоспособности сервиса"""
        return {
            "status": "healthy",
            "topics_count": len(self.topics),
            "csv_path": str(self.csv_path),
            "classification_model": self.classification_model
        }

