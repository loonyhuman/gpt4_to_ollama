"""
Глава 1: RAG - Основы
1.2 Генератор (Generator - LLM)

Этот модуль реализует компонент для генерации текста через локальный Ollama.
"""

import requests
import textwrap
import time


# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:9b"
OLLAMA_TEMPERATURE = 0.1
OLLAMA_TIMEOUT = 120


# ============================================================================
# ОСНОВНАЯ ФУНКЦИЯ ГЕНЕРАЦИИ
# ============================================================================

def ollama_generate(prompt, temperature=OLLAMA_TEMPERATURE, model=OLLAMA_MODEL):
    """
    Генерирует текст через Ollama API.
    
    Args:
        prompt (str): Текст промпта для генерации
        temperature (float): Температура для генерации (0.0 - 1.0)
        model (str): Название модели Ollama
    
    Returns:
        str: Сгенерированный текст или сообщение об ошибке
    """
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature}
    }
    
    try:
        print(f"🔄 Отправляю запрос к {model}...")
        start_time = time.time()
        
        response = requests.post(OLLAMA_URL, json=data, timeout=OLLAMA_TIMEOUT)
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            generated_text = result.get('response', '').strip()
            print(f"⏱️  Время генерации: {elapsed_time:.2f} сек")
            return generated_text
        else:
            error_msg = f"Ошибка HTTP {response.status_code}: {response.text}"
            print(f"❌ {error_msg}")
            return error_msg
            
    except requests.exceptions.Timeout:
        return f"❌ Таймаут: Ollama не ответила в течение {OLLAMA_TIMEOUT} секунд"
    
    except requests.exceptions.ConnectionError:
        return f"❌ Ошибка подключения: Убедитесь, что Ollama запущена на {OLLAMA_URL}"
    
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"


# ============================================================================
# ФУНКЦИЯ ДЛЯ ОБОГАЩЁННОГО ПРОМПТА (RAG-READY)
# ============================================================================

def call_llm_with_full_text(text_input, system_prompt=None):
    """
    Отправляет текст к LLM с системным промптом для RAG.
    
    Args:
        text_input (list or str): Текст или список текстов
        system_prompt (str): Опциональный системный промпт
    
    Returns:
        str: Ответ модели
    """
    # Если передан список, объединяем в один текст
    if isinstance(text_input, list):
        text_content = " ".join(text_input)
    else:
        text_content = text_input
    
    # Используем системный промпт по умолчанию или переданный
    if system_prompt is None:
        system_prompt = (
            "Ты опытный специалист в области машинного обучения и искусственного интеллекта. "
            "Твоя задача - подробно и доступно объяснять сложные концепции."
        )
    
    # Формируем полный промпт
    full_prompt = f"""{system_prompt}

Пожалуйста, подробно объясни и расширь следующее содержимое:

{text_content}

Дай развёрнутый ответ с примерами, если возможно."""
    
    return ollama_generate(full_prompt)


# ============================================================================
# ФУНКЦИЯ ФОРМАТИРОВАНИЯ ОТВЕТА
# ============================================================================

def print_formatted_response(response, title="Response", width=80):
    """
    Форматирует и выводит ответ модели в красивом виде.
    
    Args:
        response (str): Текст для вывода
        title (str): Заголовок блока
        width (int): Ширина переноса текста
    """
    wrapper = textwrap.TextWrapper(width=width)
    wrapped_text = wrapper.fill(text=response)
    
    print(f"\n{title}")
    print("-" * width)
    print(wrapped_text)
    print("-" * width)


# ============================================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================================

def example_simple_generation():
    """
    Пример 1: Простая генерация
    """
    print("\n" + "="*80)
    print("ПРИМЕР 1: Простая генерация")
    print("="*80)
    
    test_query = "Что такое RAG (Retrieval-Augmented Generation)?"
    print(f"📝 Запрос: {test_query}")
    
    response = call_llm_with_full_text([test_query])
    print_formatted_response(response, title="Ответ модели gemma2")


def example_custom_system_prompt():
    """
    Пример 2: Генерация с кастомным системным промптом
    """
    print("\n" + "="*80)
    print("ПРИМЕР 2: Генерация с кастомным системным промптом")
    print("="*80)
    
    specialized_system_prompt = (
        "Ты опытный преподаватель машинного обучения, объясняющий концепции для начинающих. "
        "Используй простые аналогии и примеры из реальной жизни."
    )
    
    technical_query = "Объясни, как работает TF-IDF для поиска похожих документов"
    
    print(f"📝 Запрос: {technical_query}")
    response = call_llm_with_full_text(
        [technical_query], 
        system_prompt=specialized_system_prompt
    )
    print_formatted_response(response, title="Ответ с специализированным промптом")


def example_text_list_processing():
    """
    Пример 3: Обработка списка текстов
    """
    print("\n" + "="*80)
    print("ПРИМЕР 3: Обработка списка текстов")
    print("="*80)
    
    text_chunks = [
        "RAG объединяет поиск релевантных документов",
        "с генерацией текста через большую языковую модель",
        "для создания более точных и фактически корректных ответов"
    ]
    
    print(f"📝 Текстовые блоки для обработки:")
    for i, chunk in enumerate(text_chunks, 1):
        print(f"   {i}. {chunk}")
    
    response = call_llm_with_full_text(text_chunks)
    print_formatted_response(response, title="Объединённый результат")


def example_temperature_comparison():
    """
    Пример 4: Сравнение температур
    """
    print("\n" + "="*80)
    print("ПРИМЕР 4: Сравнение температур для одного запроса")
    print("="*80)
    
    test_text = "Дай краткое определение machine learning"
    
    # Низкая температура
    print("\n1️⃣ С низкой температурой (0.1 - более консервативно):")
    response_low = ollama_generate(
        f"{test_text}. Ответь одним предложением.",
        temperature=0.1
    )
    print_formatted_response(response_low, title="Результат (temp=0.1)")
    
    # Средняя температура
    print("\n2️⃣ Со средней температурой (0.5 - баланс):")
    response_mid = ollama_generate(
        f"{test_text}. Ответь одним предложением.",
        temperature=0.5
    )
    print_formatted_response(response_mid, title="Результат (temp=0.5)")


# ============================================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("\n" + "🤖 ГЕНЕРАТОР (GENERATOR) - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    
    # Пример 1: Простая генерация
    example_simple_generation()
    
    # Пример 2: Кастомный системный промпт
    example_custom_system_prompt()
    
    # Пример 3: Обработка списка текстов
    example_text_list_processing()
    
    # Пример 4: Сравнение температур
    example_temperature_comparison()
    
    print("\n✅ Все примеры выполнены!")