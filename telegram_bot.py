"""
Telegram бот для RAG системы
Использует python-telegram-bot для обработки сообщений
Вызывает FastAPI API для генерации ответов
"""

import asyncio
from telegram import BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    MessageHandler,
    filters
)

from config import TELEGRAM_TOKEN, API_URL
from handlers import start_command, model_command, search_mode_command, button_callback, handle_message
from utils import check_api_health_sync


def main():
    """Запуск Telegram бота"""
    
    # Проверяем наличие токена
    if not TELEGRAM_TOKEN:
        print("ОШИБКА: TELEGRAM_TOKEN не установлен!")
        print("Пожалуйста, установите токен от @BotFather в файле telegram_token.txt или переменной TELEGRAM_TOKEN")
        return
    
    # Проверяем доступность API
    print("Проверка доступности API сервиса...")
    if not check_api_health_sync():
        print("ПРЕДУПРЕЖДЕНИЕ: API сервис недоступен, но бот будет запущен")
        print(f"ПРЕДУПРЕЖДЕНИЕ: Убедитесь, что FastAPI сервис запущен на {API_URL}")
    
    # Создаем приложение с callback для установки команд
    async def post_init(app: Application) -> None:
        """Устанавливает меню команд бота после инициализации"""
        commands = [
            BotCommand("start", "Начать работу с ботом"),
            BotCommand("model", "Выбрать модель для генерации"),
            BotCommand("search_mode", "Выбрать режим поиска"),
        ]
        await app.bot.set_my_commands(commands)
        print("Меню команд бота установлено")
    
    application = Application.builder().token(TELEGRAM_TOKEN).post_init(post_init).build()
    
    # Регистрируем обработчики
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("model", model_command))
    application.add_handler(CommandHandler("search_mode", search_mode_command))
    application.add_handler(CallbackQueryHandler(button_callback))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Запускаем бота (run_polling создает свой event loop)
    print("Запуск Telegram бота...")
    print("Бот готов к работе!")
    
    application.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()

