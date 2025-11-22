"""
RAG сервис - объединяет поиск в базе данных и генерацию через модели
"""

import time
from pathlib import Path
from typing import Dict, Optional, Literal
from database_service import DatabaseService
from model_service import ModelService
from topic_classification_service import TopicClassificationService


class RAGService:
    """Сервис для RAG (Retrieval-Augmented Generation)"""
    
    def __init__(
        self, 
        database_service: DatabaseService, 
        model_service: ModelService, 
        topic_classification_service: Optional[TopicClassificationService] = None,
        prompt_path: Optional[Path] = None
    ):
        """
        Инициализация RAG сервиса
        
        Args:
            database_service: Сервис для работы с базой данных
            model_service: Сервис для работы с моделями
            topic_classification_service: Сервис для классификации тем (опционально)
            prompt_path: Путь к файлу с промтом (по умолчанию prompt.txt в той же директории)
        """
        self.database_service = database_service
        self.model_service = model_service
        self.topic_classification_service = topic_classification_service
        
        # Загружаем промт из файла
        if prompt_path is None:
            prompt_path = Path(__file__).parent / "prompt.txt"
        
        self.prompt_template = self._load_prompt(prompt_path)
        
        print("RAG Service инициализирован")
    
    def _load_prompt(self, prompt_path: Path) -> str:
        """
        Загружает промт из файла
        
        Args:
            prompt_path: Путь к файлу с промтом
            
        Returns:
            Шаблон промта
        """
        try:
            if not prompt_path.exists():
                raise FileNotFoundError(f"Файл с промтом не найден: {prompt_path}")
            
            prompt_template = prompt_path.read_text(encoding="utf-8")
            print(f"Промт загружен из {prompt_path}")
            return prompt_template
        except Exception as e:
            print(f"Ошибка загрузки промта из {prompt_path}: {e}")
            print("Используется промт по умолчанию")
            # Возвращаем промт по умолчанию
            return """Ты учитель английского, который объясняет вопросы согласно материалам учебника.

ВОПРОС студента: {question}

Учебные материалы:
{context}

Нужно красиво оформить объяснение без markdown, только текстом, абзацами и списками (цифрами).
Не все учебные материалы могут быть полезны для ответа на вопрос, поэтому не используй их если они не относятся к вопросу.
ОТВЕЧАЙ НА РУССКОМ ЯЗЫКЕ.
НЕ ПОВТОРЯЙ ВОПРОС В ОТВЕТЕ. Начинай сразу с объяснения.
Объяснение должно быть подробным и понятным.

Твоё объяснение на русском согласно учебным материалам (сразу объясняй тему):"""
    
    def _create_prompt(self, context: str, question: str) -> str:
        """
        Создает промпт для генерации, подставляя контекст и вопрос в шаблон
        
        Args:
            context: Контекст из базы данных
            question: Вопрос пользователя
            
        Returns:
            Готовый промт для модели
        """
        return self.prompt_template.format(question=question, context=context)
    
    def generate_answer(
        self,
        question: str,
        model_name: str = "gemma",
        top_k: int = 3,
        max_tokens: Optional[int] = None,
        search_mode: Literal["rag", "topic_based"] = "topic_based"
    ) -> Dict:
        """
        Полный RAG пайплайн: поиск + генерация
        
        Args:
            question: Вопрос пользователя
            model_name: Имя модели ("gemma" или "qwen")
            top_k: Количество результатов из базы (для режима RAG)
            max_tokens: Максимальная длина ответа
            search_mode: Режим поиска ("rag" - обычный RAG, "topic_based" - через классификацию тем)
        
        Returns:
            Словарь с результатами поиска и сгенерированным ответом
        """
        start_time = time.time()
        
        # Выбираем режим поиска
        classification_info = None
        if search_mode == "topic_based" and self.topic_classification_service:
            context, source, classification_info = self._get_context_from_topics(question)
        else:
            # Обычный RAG поиск
            search_results = self.database_service.search(question, top_k=top_k)
            
            if not search_results:
                return {
                    "answer": "Не удалось найти релевантную информацию в базе данных.",
                    "context": "",
                    "source": "unknown",
                    "time": time.time() - start_time,
                    "results_count": 0,
                    "classification_info": None
                }
            
            # Объединяем все результаты в один контекст
            context_parts = []
            for i, result in enumerate(search_results, 1):
                context_parts.append(f"[Результат {i}]\n{result['text']}")
            
            context = "\n\n".join(context_parts)
            source = search_results[0]['source']
        
        if not context:
            return {
                "answer": "Не удалось найти релевантную информацию.",
                "context": "",
                "source": "unknown",
                "time": time.time() - start_time,
                "results_count": 0,
                "classification_info": classification_info
            }
        
        # Создаем промпт с вопросом и контекстом
        prompt = self._create_prompt(context, question)
        
        # Генерация ответа
        answer = self.model_service.generate(
            prompt=prompt,
            model_name=model_name,
            max_tokens=max_tokens or 1000
        )
        
        return {
            "answer": answer,
            "context": context,
            "source": source,
            "time": time.time() - start_time,
            "results_count": len(context.split("[Результат")) - 1 if "[Результат" in context else 1,
            "classification_info": classification_info
        }
    
    def _get_context_from_topics(self, question: str) -> tuple:
        """
        Получает контекст через классификацию тем
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Кортеж (контекст, источник, информация_о_классификации)
            информация_о_классификации: dict с ключами:
                - raw_classification_answer: сырой ответ классификатора
                - topics_info: список словарей с информацией о каждой теме
                  [{"topic": str, "found_in_csv": bool}]
        """
        if not self.topic_classification_service:
            return "", "unknown", None
        
        # Классифицируем темы
        topics, raw_answer = self.topic_classification_service.classify_topics(question)
        
        if not topics:
            return "", "unknown", {
                "raw_classification_answer": raw_answer,
                "topics_info": []
            }
        
        context_parts = []
        sources = []
        topics_info = []
        
        # Для каждой темы ищем в CSV
        for i, topic in enumerate(topics, 1):
            csv_result = self.topic_classification_service.search_in_csv(topic)
            found_in_csv = csv_result is not None
            
            topics_info.append({
                "topic": topic,
                "found_in_csv": found_in_csv
            })
            
            if csv_result:
                # Найдено в CSV
                context_parts.append(f"[Результат {i}]\n{csv_result['text']}")
                sources.append("csv")
            else:
                # Не найдено в CSV - ищем в RAG с top_k=1
                rag_results = self.database_service.search(topic, top_k=1)
                if rag_results:
                    context_parts.append(f"[Результат {i}]\n{rag_results[0]['text']}")
                    sources.append(rag_results[0].get('source', 'rag'))
        
        context = "\n\n".join(context_parts)
        source = sources[0] if sources else "unknown"
        
        classification_info = {
            "raw_classification_answer": raw_answer,
            "topics_info": topics_info
        }
        
        return context, source, classification_info
    
    def check_health(self) -> Dict:
        """Проверка работоспособности"""
        db_health = self.database_service.health_check()
        model_health = self.model_service.health_check()
        
        return {
            "status": "healthy" if db_health.get("status") == "healthy" and model_health.get("status") == "healthy" else "unhealthy",
            "database": db_health,
            "models": model_health
        }
