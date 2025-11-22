"""
FastAPI сервис для Telegram бота
Поддерживает 2 модели: gemma-2-2b-it и qwen3-4b-instruct-2507
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Literal
from pathlib import Path
import uvicorn

from database_service import DatabaseService
from model_service import ModelService
from rag_service import RAGService
from topic_classification_service import TopicClassificationService

app = FastAPI(title="RAG Telegram Bot API", version="1.0.0")

# Глобальные сервисы (инициализируются при старте)
database_service = None
model_service = None
topic_classification_service = None
rag_service = None


@app.on_event("startup")
async def startup_event():
    """Инициализация всех сервисов при запуске приложения"""
    global database_service, model_service, topic_classification_service, rag_service
    
    print("\n" + "="*60)
    print("Инициализация сервисов...")
    print("="*60)
    
    # 1. Инициализация Database Service
    current_dir = Path(__file__).parent
    qdrant_path = current_dir / "qdrant_db"
    
    print("\nИнициализация Database Service...")
    database_service = DatabaseService(
        qdrant_path=qdrant_path,
        collection_name="english_articles"
    )
    
    # 2. Инициализация Model Service
    print("\nИнициализация Model Service...")
    model_service = ModelService()
    
    # 3. Загрузка всех моделей
    print("\nЗагрузка всех моделей...")
    model_service.load_all_models()
    
    # 4. Инициализация Topic Classification Service
    print("\nИнициализация Topic Classification Service...")
    csv_path = current_dir / "native_english_grammar_articles.csv"
    if csv_path.exists():
        topic_classification_service = TopicClassificationService(
            model_service=model_service,
            csv_path=csv_path
        )
        print("Topic Classification Service инициализирован")
    else:
        print(f"CSV файл не найден: {csv_path}")
        print("Topic Classification Service не будет доступен")
        topic_classification_service = None
    
    # 5. Инициализация RAG Service
    print("\nИнициализация RAG Service...")
    rag_service = RAGService(
        database_service=database_service,
        model_service=model_service,
        topic_classification_service=topic_classification_service
    )
    
    print("\n" + "="*60)
    print("Все сервисы инициализированы и готовы к работе!")
    print("="*60 + "\n")


class QueryRequest(BaseModel):
    question: str
    model: Literal["gemma", "qwen"] = "gemma"
    top_k: int = 3
    max_tokens: Optional[int] = 1000
    search_mode: Literal["rag", "topic_based"] = "topic_based"


class ClassifyRequest(BaseModel):
    question: str


class ClassifyResponse(BaseModel):
    raw_classification_answer: str
    topics_info: list


class ClassificationInfo(BaseModel):
    raw_classification_answer: str
    topics_info: list

class QueryResponse(BaseModel):
    answer: str
    context: str
    model_used: str
    time_seconds: float
    source: str
    classification_info: Optional[ClassificationInfo] = None


@app.get("/")
async def root():
    return {
        "service": "RAG Telegram Bot API",
        "status": "running",
        "models": ["gemma-2-2b-it", "qwen3-4b-instruct-2507"]
    }


@app.get("/health")
async def health_check():
    """Проверка работоспособности сервиса"""
    if rag_service is None:
        return {"status": "initializing", "message": "Сервисы еще загружаются..."}
    
    try:
        status = rag_service.check_health()
        return {"status": "healthy", **status}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.post("/api/classify", response_model=ClassifyResponse)
async def classify_topics(request: ClassifyRequest):
    """
    Классифицирует темы для вопроса (только классификация, без генерации ответа).
    Используется для быстрого получения результатов классификации.
    """
    if topic_classification_service is None:
        raise HTTPException(status_code=503, detail="Topic Classification Service недоступен.")
    
    try:
        # Классифицируем темы
        topics, raw_answer = topic_classification_service.classify_topics(request.question)
        
        # Для каждой темы проверяем наличие в CSV
        topics_info = []
        for topic in topics:
            csv_result = topic_classification_service.search_in_csv(topic)
            topics_info.append({
                "topic": topic,
                "found_in_csv": csv_result is not None
            })
        
        return ClassifyResponse(
            raw_classification_answer=raw_answer,
            topics_info=topics_info
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка классификации: {str(e)}")


@app.post("/api/generate", response_model=QueryResponse)
async def generate_answer(request: QueryRequest):
    """
    Генерирует ответ на вопрос используя выбранную модель.
    
    Args:
        request: Запрос с вопросом и параметрами
    
    Returns:
        Ответ с объяснением, контекстом и метаданными
    """
    if rag_service is None:
        raise HTTPException(status_code=503, detail="Сервисы еще загружаются. Попробуйте через несколько секунд.")
    
    try:
        result = rag_service.generate_answer(
            question=request.question,
            model_name=request.model,
            top_k=request.top_k,
            max_tokens=request.max_tokens,
            search_mode=request.search_mode
        )
        
        classification_info = None
        if result.get("classification_info"):
            classification_info = ClassificationInfo(**result["classification_info"])
        
        return QueryResponse(
            answer=result["answer"],
            context=result["context"][:500] + "..." if len(result["context"]) > 500 else result["context"],
            model_used=request.model,
            time_seconds=result["time"],
            source=result["source"],
            classification_info=classification_info
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации: {str(e)}")


if __name__ == "__main__":
    print("Запуск RAG сервиса для Telegram бота...")
    print("API будет доступен на http://localhost:8000")
    print("Документация: http://localhost:8000/docs")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

