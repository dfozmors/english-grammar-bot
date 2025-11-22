"""
Сервис для управления LLM моделями
Загружает и управляет моделями gemma и qwen
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from typing import Dict, Optional, Tuple, List


class ModelService:
    """Сервис для управления LLM моделями"""
    
    def __init__(self):
        """Инициализация сервиса моделей"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models: Dict[str, Tuple] = {}  # {"gemma": (model, tokenizer), "qwen": (model, tokenizer)}
        
        # Маппинг имен моделей
        self.model_map = {
            "gemma": "google/gemma-2-2b-it",
            "qwen": "Qwen/Qwen3-4B-Instruct-2507"
        }
        
        print(f"Model Service инициализирован")
        print(f"Устройство: {self.device}")
    
    def load_model(self, model_name: str) -> Tuple:
        """
        Загружает модель
        
        Args:
            model_name: Имя модели ("gemma" или "qwen")
        
        Returns:
            Кортеж (model, tokenizer)
        """
        if model_name in self.models:
            return self.models[model_name]
        
        if model_name not in self.model_map:
            raise ValueError(f"Неизвестная модель: {model_name}. Доступные: {list(self.model_map.keys())}")
        
        full_model_name = self.model_map[model_name]
        print(f"Загрузка модели: {model_name} ({full_model_name})...")
        
        try:
            # Для Qwen моделей
            if "qwen" in full_model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(
                    full_model_name,
                    trust_remote_code=True
                )
                model = AutoModelForCausalLM.from_pretrained(
                    full_model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    trust_remote_code=True
                )
            else:
                # Для других моделей (gemma и т.д.)
                tokenizer = AutoTokenizer.from_pretrained(full_model_name)
                model = AutoModelForCausalLM.from_pretrained(
                    full_model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    low_cpu_mem_usage=True
                )
            
            if self.device == "cpu":
                model = model.to(self.device)
            
            self.models[model_name] = (model, tokenizer)
            print(f"Модель {model_name} загружена")
            
            if self.device == "cuda":
                memory = torch.cuda.memory_allocated() / 1024**3
                print(f"GPU память: {memory:.2f} GB")
            
            return model, tokenizer
        
        except Exception as e:
            print(f"Ошибка загрузки модели {model_name}: {e}")
            raise
    
    def load_all_models(self):
        """Загружает все доступные модели"""
        print("\n" + "="*60)
        print("Загрузка всех моделей...")
        print("="*60)
        
        for model_name in self.model_map.keys():
            try:
                self.load_model(model_name)
            except Exception as e:
                print(f"Не удалось загрузить модель {model_name}: {e}")
        
        print("="*60)
        print(f"Загружено моделей: {len(self.models)}/{len(self.model_map)}")
        print("="*60 + "\n")
    
    def generate(
        self,
        prompt: str,
        model_name: str,
        max_tokens: Optional[int] = None,
        temperature: float = 0.3,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1
    ) -> str:
        """
        Генерирует текст используя выбранную модель
        
        Args:
            prompt: Промпт для генерации
            model_name: Имя модели ("gemma" или "qwen")
            max_tokens: Максимальная длина ответа
            temperature: Температура генерации
            top_p: Ядерная выборка
            top_k: Топ-K выборка
            repetition_penalty: Штраф за повторения
        
        Returns:
            Сгенерированный текст
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не загружена. Доступные: {list(self.models.keys())}")
        
        model, tokenizer = self.models[model_name]
        
        # Токенизация
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8000)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Генерация
        with torch.no_grad():
            # Создаем класс для остановки генерации при обнаружении нежелательных паттернов
            class StopOnUnwantedPattern(StoppingCriteria):
                def __init__(self, tokenizer, stop_patterns, prompt_length):
                    self.tokenizer = tokenizer
                    self.stop_patterns = stop_patterns
                    self.prompt_length = prompt_length
                
                def __call__(self, input_ids, scores, **kwargs):
                    # Проверяем только сгенерированную часть (после промпта)
                    if input_ids.shape[1] <= self.prompt_length:
                        return False  # Еще не начали генерировать
                    
                    # Декодируем только последние 200 символов сгенерированного текста
                    generated_ids = input_ids[0][self.prompt_length:]
                    if len(generated_ids) == 0:
                        return False
                    
                    # Декодируем только последние токены для проверки
                    recent_text = self.tokenizer.decode(generated_ids[-50:], skip_special_tokens=False)
                    
                    # Проверяем наличие нежелательных паттернов только в конце
                    for pattern in self.stop_patterns:
                        if pattern in recent_text:
                            return True  # Останавливаем генерацию
                    
                    return False  # Продолжаем генерацию
            
            # Паттерны для остановки (только те, что точно указывают на нежелательный контент)
            stop_patterns = [
                '\n```html',
                '\n```\n',
                '\n``html',
                '\n``\n',
            ]
            
            prompt_length = inputs['input_ids'].shape[1]
            
            # Создаем stopping criteria
            stopping_criteria = StoppingCriteriaList([
                StopOnUnwantedPattern(tokenizer, stop_patterns, prompt_length)
            ])
            
            gen_kwargs = {
                'temperature': temperature,
                'top_p': top_p,
                'top_k': top_k,
                'do_sample': True,
                'repetition_penalty': repetition_penalty,
                'pad_token_id': tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.eos_token_id,
                'stopping_criteria': stopping_criteria
            }
            
            if max_tokens is not None:
                gen_kwargs['max_new_tokens'] = max_tokens
            
            outputs = model.generate(**inputs, **gen_kwargs)
        
        # Декодирование - сохраняем форматирование
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Для инструкционных моделей нужно правильно извлечь ответ
        # Убираем промпт из ответа
        if generated_text.startswith(prompt):
            answer = generated_text[len(prompt):].strip()
        else:
            # Если промпт не в начале, ищем только сгенерированную часть
            prompt_ids = inputs['input_ids'][0]
            generated_ids = outputs[0][len(prompt_ids):]
            answer = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()
        
        # Удаляем возможные префиксы типа "ОТВЕТ на РУССКОМ:", "ОТВЕТ:", "Ответ:" и т.д.
        import re
        answer = re.sub(r'^(ОТВЕТ\s*(на\s*РУССКОМ)?:?\s*|Ответ:?\s*)', '', answer, flags=re.IGNORECASE).strip()
        
        # Очищаем специальные токены форматирования моделей, но сохраняем HTML теги
        import re
        # Удаляем специальные токены моделей (но сохраняем HTML теги)
        answer = re.sub(r'<\|[^|]+\|>', '', answer)  # Удаляем теги вида <|tag|>
        # Удаляем XML-подобные теги моделей (но не HTML теги b, i, u, code)
        answer = re.sub(r'<(?!\/?(?:b|i|u|code|strong|em|pre|a)\b)[^>]+>', '', answer)
        
        # Удаляем markdown разметку
        answer = re.sub(r'\*\*\*+', '', answer)  # Удаляем ***
        answer = re.sub(r'---+\s*', '', answer)  # Удаляем ---
        answer = re.sub(r'===+\s*', '', answer)  # Удаляем ===
        answer = re.sub(r'##+\s*', '', answer)  # Удаляем ## заголовки
        answer = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', answer)  # Конвертируем **текст** в <b>текст</b>
        answer = re.sub(r'\*([^*]+)\*', r'<i>\1</i>', answer)  # Конвертируем *текст* в <i>текст</i>
        answer = re.sub(r'__([^_]+)__', r'<u>\1</u>', answer)  # Конвертируем __текст__ в <u>текст</u>
        answer = re.sub(r'`([^`]+)`', r'<code>\1</code>', answer)  # Конвертируем `текст` в <code>текст</code>
        
        # Убираем лишние пробелы, но сохраняем переносы строк
        lines = answer.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            # Пропускаем пустые строки, но сохраняем одну для разделения абзацев
            if line or (cleaned_lines and cleaned_lines[-1] != ''):
                cleaned_lines.append(line)
        
        answer = '\n'.join(cleaned_lines)
        
        # Убираем множественные пустые строки (оставляем максимум одну)
        answer = re.sub(r'\n{3,}', '\n\n', answer)
        
        # Удаляем блоки с ```html, ``` и другие markdown блоки кода
        answer = re.sub(r'```html\s*', '', answer, flags=re.IGNORECASE)
        answer = re.sub(r'```\s*', '', answer)
        answer = re.sub(r'`([^`]+)`', r'<code>\1</code>', answer)  # Конвертируем одиночные ` в <code>
        
        # Удаляем дублирующиеся длинные английские блоки (но сохраняем примеры в <i> тегах)
        # Только если ответ достаточно длинный (больше 200 символов), чтобы не удалить весь ответ
        if len(answer) > 200:
            lines = answer.split('\n')
            cleaned_lines = []
            seen_english_blocks = set()  # Для отслеживания дубликатов
            
            for i, line in enumerate(lines):
                line_stripped = line.strip()
                
                # Если строка пустая
                if not line_stripped:
                    if cleaned_lines and cleaned_lines[-1] != '':
                        cleaned_lines.append('')
                    continue
                
                # Проверяем, является ли строка английским текстом (без кириллицы)
                is_english = line_stripped and not any('\u0400' <= c <= '\u04FF' for c in line_stripped)
                # Проверяем, является ли это примером (в <i> тегах или короткая строка)
                is_example = '<i>' in line_stripped or '<code>' in line_stripped or len(line_stripped) < 50
                
                # Если это длинный английский блок после русского текста - пропускаем
                if is_english and not is_example and len(line_stripped) > 100:
                    # Проверяем, был ли перед этим русский текст
                    if cleaned_lines:
                        prev_text = ' '.join(cleaned_lines[-10:])  # Проверяем больше контекста
                        has_cyrillic_prev = any('\u0400' <= c <= '\u04FF' for c in prev_text)
                        if has_cyrillic_prev:
                            # Проверяем на дубликаты (похожий текст уже был)
                            line_normalized = line_stripped.lower()[:100]  # Первые 100 символов для сравнения
                            if line_normalized in seen_english_blocks:
                                continue  # Пропускаем дубликат
                            seen_english_blocks.add(line_normalized)
                            continue  # Пропускаем этот английский блок
                
                cleaned_lines.append(line)
            
            answer = '\n'.join(cleaned_lines)
        
        # Удаляем повторяющиеся блоки текста (только если ответ достаточно длинный)
        # Разбиваем на абзацы и удаляем дубликаты
        if len(answer) > 300:  # Только для длинных ответов
            paragraphs = answer.split('\n\n')
            unique_paragraphs = []
            seen_paragraphs = set()
            
            for para in paragraphs:
                para_stripped = para.strip()
                if not para_stripped:
                    # Пустые абзацы добавляем только если предыдущий не был пустым
                    if unique_paragraphs and unique_paragraphs[-1] != '':
                        unique_paragraphs.append('')
                    continue
                
                # Нормализуем для сравнения (первые 200 символов)
                para_normalized = para_stripped.lower()[:200]
                # Проверяем на дубликаты только если абзац достаточно длинный
                if len(para_stripped) > 100 and para_normalized in seen_paragraphs:
                    continue  # Пропускаем дубликат
                
                unique_paragraphs.append(para)
                if para_normalized:
                    seen_paragraphs.add(para_normalized)
            
            answer = '\n\n'.join(unique_paragraphs)
        
        # Убираем пустые строки в начале и конце
        answer = answer.strip()
        
        return answer
    
    def get_loaded_models(self) -> List[str]:
        """Возвращает список загруженных моделей"""
        return list(self.models.keys())
    
    def health_check(self) -> Dict:
        """Проверка работоспособности сервиса"""
        return {
            "status": "healthy",
            "device": self.device,
            "models_loaded": self.get_loaded_models(),
            "total_models": len(self.model_map),
            "available_models": list(self.model_map.keys())
        }

