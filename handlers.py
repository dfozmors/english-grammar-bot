"""
Обработчики команд и сообщений для Telegram бота
"""

import asyncio
import re
import httpx
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ContextTypes

from config import API_URL, API_TIMEOUT, DEFAULT_TOP_K, DEFAULT_MAX_TOKENS
from user_state import get_user_model, set_user_model, get_user_search_mode, set_user_search_mode
from utils import split_message


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка команды /start"""
    welcome_text = """
Привет! 👋 Я бот для изучения английской грамматики.

📚 Я могу объяснить грамматические правила на основе учебников.

🤖 Доступные модели:
• gemma - быстрая и качественная
• qwen - более детальные объяснения

💡 Как использовать:
1. Выберите модель: /model (появятся кнопки для выбора)
2. Выберите режим поиска: /search_mode
3. Задайте вопрос по английской грамматике

Пример: "Когда используется Present Perfect?"

🔍 Режимы поиска:
• RAG - обычный поиск по векторной базе
• Topic-based - поиск через классификацию тем (CSV + RAG)
"""
    await update.message.reply_text(welcome_text)


async def search_mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка команды /search_mode - показывает кнопки выбора режима поиска"""
    keyboard = [
        [
            InlineKeyboardButton("RAG (обычный)", callback_data="search_rag"),
            InlineKeyboardButton("Topic-based", callback_data="search_topic_based")
        ]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await update.message.reply_text(
        "🔍 Выберите режим поиска:\n\n"
        "• RAG - обычный поиск по векторной базе данных\n"
        "• Topic-based - классификация тем → поиск в CSV → если не найдено, то RAG",
        reply_markup=reply_markup
    )


async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка команды /model - показывает кнопки выбора модели"""
    keyboard = [
        [
            InlineKeyboardButton("Gemma", callback_data="model_gemma"),
            InlineKeyboardButton("Qwen", callback_data="model_qwen")
        ]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    await update.message.reply_text(
        "🤖 Выберите модель для генерации ответов:",
        reply_markup=reply_markup
    )


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка нажатия на кнопки выбора модели или режима поиска"""
    query = update.callback_query
    await query.answer()
    
    user_id = query.from_user.id
    
    # Проверяем тип callback
    if query.data.startswith("model_"):
        # Выбор модели
        model = query.data.replace("model_", "")  # "gemma" или "qwen"
        set_user_model(user_id, model)
        await query.edit_message_text(
            f"✅ Выбрана модель: **{model}**\n\nТеперь вы можете задавать вопросы!",
            parse_mode="Markdown"
        )
    elif query.data.startswith("search_"):
        # Выбор режима поиска
        mode = query.data.replace("search_", "")  # "rag" или "topic_based"
        set_user_search_mode(user_id, mode)
        
        mode_name = "RAG (обычный)" if mode == "rag" else "Topic-based"
        await query.edit_message_text(
            f"✅ Выбран режим поиска: **{mode_name}**\n\nТеперь вы можете задавать вопросы!",
            parse_mode="Markdown"
        )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка обычных сообщений (вопросов)"""
    user_id = update.effective_user.id
    question = update.message.text
    
    # Получаем выбранную модель и режим поиска пользователя
    model = get_user_model(user_id)
    search_mode = get_user_search_mode(user_id)
    
    # Отправляем сообщение "Ваш вопрос обрабатывается"
    try:
        processing_msg = await update.message.reply_text("⏳ Ваш запрос обрабатывается...")
    except Exception as e:
        print(f"ПРЕДУПРЕЖДЕНИЕ: Не удалось отправить сообщение обработки: {e}")
        processing_msg = None
    
    # Задача для постоянного показа индикатора "печатает..."
    typing_task = None
    
    async def keep_typing():
        """Постоянно показывает индикатор 'печатает...'"""
        while True:
            try:
                await update.message.chat.send_action("typing")
                await asyncio.sleep(3)  # Telegram показывает typing до 5 секунд
            except Exception:
                break
    
    try:
        # Запускаем задачу для постоянного показа typing
        typing_task = asyncio.create_task(keep_typing())
        
        async with httpx.AsyncClient(timeout=API_TIMEOUT) as client:
            # Если используется режим topic_based, сначала вызываем классификацию отдельно
            if search_mode == "topic_based":
                try:
                    classify_response = await client.post(
                        f"{API_URL}/api/classify",
                        json={"question": question}
                    )
                    
                    if classify_response.status_code == 200:
                        classify_result = classify_response.json()
                        
                        # Останавливаем задачу typing временно
                        if typing_task:
                            typing_task.cancel()
                            try:
                                await typing_task
                            except asyncio.CancelledError:
                                pass
                        
                        # Отправляем список тем с галочками/крестиками
                        topics_info = classify_result.get("topics_info", [])
                        if topics_info:
                            topics_text = "📋 Найденные темы:\n\n"
                            for topic_info in topics_info:
                                topic = topic_info.get("topic", "")
                                found = topic_info.get("found_in_csv", False)
                                status = "✓" if found else "✗"
                                topics_text += f"{status} {topic}\n"
                            
                            topics_parts = split_message(topics_text, max_length=4096)
                            for part in topics_parts:
                                await update.message.reply_text(part)
                        else:
                            # Если тем не найдено
                            await update.message.reply_text("📋 Найденные темы:\n\n(Темы не найдены)")
                        
                        # Возобновляем задачу typing для генерации
                        typing_task = asyncio.create_task(keep_typing())
                except Exception as e:
                    print(f"ПРЕДУПРЕЖДЕНИЕ: Ошибка при классификации: {e}")
                    # Продолжаем с обычной генерацией
            
            # Вызываем FastAPI API для генерации ответа
            response = await client.post(
                f"{API_URL}/api/generate",
                json={
                    "question": question,
                    "model": model,
                    "top_k": DEFAULT_TOP_K,
                    "max_tokens": DEFAULT_MAX_TOKENS,
                    "search_mode": search_mode
                }
            )
            
            # Останавливаем задачу typing
            if typing_task:
                typing_task.cancel()
                try:
                    await typing_task
                except asyncio.CancelledError:
                    pass
            
            # Удаляем сообщение "Ваш запрос обрабатывается"
            if processing_msg:
                try:
                    await processing_msg.delete()
                except Exception as e:
                    print(f"ПРЕДУПРЕЖДЕНИЕ: Не удалось удалить сообщение обработки: {e}")
            
            if response.status_code == 200:
                result = response.json()
                answer = result["answer"]
                
                # Формируем полный текст ответа с HTML форматированием
                full_text = f"<b>Ответ (модель: {model}):</b>\n\n{answer}"
                
                # Разбиваем на части, если нужно
                message_parts = split_message(full_text, max_length=4096)
                
                # Отправляем первую часть с HTML форматированием
                if message_parts:
                    try:
                        # Пробуем отправить с HTML
                        await update.message.reply_text(
                            message_parts[0],
                            parse_mode="HTML"
                        )
                    except Exception as e:
                        # Если ошибка парсинга HTML, отправляем без форматирования
                        print(f"ПРЕДУПРЕЖДЕНИЕ: Ошибка парсинга HTML, отправляю как обычный текст: {e}")
                        # Убираем HTML теги перед отправкой
                        clean_text = re.sub(r'<[^>]+>', '', message_parts[0])
                        await update.message.reply_text(clean_text)
                    
                    # Отправляем остальные части
                    for part in message_parts[1:]:
                        try:
                            await update.message.reply_text(part, parse_mode="HTML")
                        except Exception:
                            # Убираем HTML теги перед отправкой
                            clean_text = re.sub(r'<[^>]+>', '', part)
                            await update.message.reply_text(clean_text)
            elif response.status_code == 503:
                await update.message.reply_text(
                    "⏳ Сервис еще загружается. Пожалуйста, подождите несколько секунд и попробуйте снова."
                )
            else:
                error_msg = response.json().get("detail", "Неизвестная ошибка")
                await update.message.reply_text(
                    f"❌ Ошибка при генерации ответа:\n{error_msg}"
                )
    
    except httpx.TimeoutException:
        # Останавливаем задачу typing
        if typing_task:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
        
        # Удаляем сообщение "Ваш запрос обрабатывается"
        if processing_msg:
            try:
                await processing_msg.delete()
            except Exception:
                pass
        
        await update.message.reply_text(
            f"⏱️ Превышено время ожидания ответа ({int(API_TIMEOUT / 60)} минут).\n"
            "Генерация может занимать время, особенно для сложных вопросов.\n"
            "Попробуйте еще раз или упростите вопрос."
        )
    except httpx.ConnectError:
        # Останавливаем задачу typing
        if typing_task:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
        
        # Удаляем сообщение "Ваш запрос обрабатывается"
        if processing_msg:
            try:
                await processing_msg.delete()
            except Exception:
                pass
        
        await update.message.reply_text(
            "🔌 Не удалось подключиться к API сервису.\n"
            f"Убедитесь, что FastAPI сервис запущен на {API_URL}"
        )
    except Exception as e:
        # Останавливаем задачу typing
        if typing_task:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
        
        # Удаляем сообщение "Ваш запрос обрабатывается"
        if processing_msg:
            try:
                await processing_msg.delete()
            except Exception:
                pass
        
        print(f"ОШИБКА: Ошибка при обработке сообщения: {e}")
        import traceback
        traceback.print_exc()
        await update.message.reply_text(
            f"❌ Произошла ошибка: {str(e)}"
        )

