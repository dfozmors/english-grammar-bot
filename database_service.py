"""
Сервис для работы с векторной базой данных Qdrant
Отвечает только за поиск в базе данных
"""

from pathlib import Path
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from typing import List, Dict


class DatabaseService:
    """Сервис для поиска в векторной базе данных Qdrant"""
    
    def __init__(self, qdrant_path: Path, collection_name: str = "english_articles"):
        """
        Инициализация сервиса базы данных
        
        Args:
            qdrant_path: Путь к базе данных Qdrant
            collection_name: Имя коллекции
        """
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        
        # Загружаем модели и клиент при инициализации
        print("Загрузка модели эмбеддингов...")
        self.embedding_model = SentenceTransformer("ai-forever/ru-en-RoSBERTa")
        print(f"Модель эмбеддингов загружена")
        
        print("Подключение к Qdrant...")
        self.client = QdrantClient(path=str(self.qdrant_path))
        print(f"Подключено к Qdrant: {self.qdrant_path}")
        
        # Проверка коллекции
        collections = self.client.get_collections()
        collection_names = [col.name for col in collections.collections]
        if self.collection_name not in collection_names:
            raise ValueError(f"Коллекция '{self.collection_name}' не найдена. Доступные: {collection_names}")
        
        collection_info = self.client.get_collection(self.collection_name)
        print(f"Коллекция '{self.collection_name}': {collection_info.points_count} векторов")
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Поиск в векторной базе данных
        
        Args:
            query: Текстовый запрос
            top_k: Количество результатов для возврата
        
        Returns:
            Список найденных результатов с метаданными
        """
        # Создаем эмбеддинг для запроса
        query_vector = self.embedding_model.encode(query).tolist()
        
        # Поиск в базе данных
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k
        )
        
        # Форматирование результатов
        results = []
        for point in search_result:
            results.append({
                'id': point.id,
                'score': point.score,
                'text': point.payload.get('text', '') if point.payload else '',
                'source': point.payload.get('source', 'unknown') if point.payload else 'unknown',
                'metadata': point.payload or {}
            })
        
        return results
    
    def get_best_match(self, query: str, top_k: int = 3) -> Dict:
        """
        Получает лучший результат поиска
        
        Args:
            query: Текстовый запрос
            top_k: Количество результатов для проверки
        
        Returns:
            Лучший результат или пустой словарь если ничего не найдено
        """
        results = self.search(query, top_k=top_k)
        if results:
            return results[0]
        return {}
    
    def health_check(self) -> Dict:
        """Проверка работоспособности сервиса"""
        try:
            collections = self.client.get_collections()
            collection_info = self.client.get_collection(self.collection_name)
            
            return {
                "status": "healthy",
                "qdrant_connected": True,
                "collection_exists": True,
                "collection_name": self.collection_name,
                "points_count": collection_info.points_count,
                "embedding_model_loaded": self.embedding_model is not None
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }

