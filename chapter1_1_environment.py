"""
Глава 1: RAG - Основы
1.1 Среда (Environment Setup)

Этот модуль осуществляет настройку окружения для работы с локальной Ollama.
"""

import requests
import sys


# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:9b"
OLLAMA_TIMEOUT = 60


# ============================================================================
# ФУНКЦИИ ПРОВЕРКИ СОЕДИНЕНИЯ
# ============================================================================

def test_ollama_connection():
    """
    Тестирует соединение с локальным Ollama API.
    
    Отправляет простой тестовый запрос и проверяет ответ.
    
    Returns:
        bool: True если подключение успешно, False иначе
    """
    test_prompt = "Расскажи в одной строке, что такое RAG"
    data = {
        "model": OLLAMA_MODEL,
        "prompt": test_prompt,
        "stream": False
    }
    
    try:
        print("🔄 Попытка подключения к Ollama...")
        response = requests.post(OLLAMA_URL, json=data, timeout=OLLAMA_TIMEOUT)
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Ollama работает корректно!")
            print(f"📝 Тестовый ответ: {result['response']}")
            return True
        else:
            print(f"❌ Ошибка HTTP: {response.status_code}")
            print(f"Ответ: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ ОШИБКА: Невозможно подключиться к Ollama")
        print(f"   Убедитесь, что Ollama запущена на {OLLAMA_URL}")
        print(f"   Команда запуска: ollama serve")
        return False
    
    except Exception as e:
        print(f"❌ Неожиданная ошибка: {e}")
        return False


def list_available_models():
    """
    Показывает все доступные модели в Ollama.
    
    Returns:
        bool: True если модели найдены, False иначе
    """
    try:
        tags_url = "http://localhost:11434/api/tags"
        response = requests.get(tags_url, timeout=5)
        
        if response.status_code == 200:
            models = response.json()
            if 'models' in models and models['models']:
                print("📦 Доступные модели в Ollama:")
                for model in models['models']:
                    print(f"   - {model.get('name', 'unknown')}")
                return True
            else:
                print("❌ Модели не найдены. Загрузите модель командой:")
                print(f"   ollama pull {OLLAMA_MODEL}")
                return False
    
    except Exception as e:
        print(f"⚠️ Ошибка при проверке моделей: {e}")
        return False


def print_environment_status(connection_ok, models_ok):
    """
    Выводит итоговый статус окружения.
    
    Args:
        connection_ok (bool): Статус подключения к Ollama
        models_ok (bool): Статус загруженных моделей
    """
    print("\n" + "="*60)
    print("📊 СТАТУС ОКРУЖЕНИЯ")
    print("="*60)
    print(f"✓ Библиотеки установлены: ✅")
    print(f"✓ Соединение с Ollama: {'✅' if connection_ok else '❌'}")
    print(f"✓ Модели загружены: {'✅' if models_ok else '❌'}")
    print("="*60)
    
    if connection_ok and models_ok:
        print("\n🎉 Окружение готово к использованию!")
        return True
    else:
        print("\n⚠️ Требуется настройка. Проверьте сообщения об ошибках выше.")
        return False


# ============================================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("🚀 ИНИЦИАЛИЗАЦИЯ ОКРУЖЕНИЯ ДЛЯ RAG\n")
    
    # Проверяем соединение
    connection_ok = test_ollama_connection()
    
    print()
    
    # Проверяем доступные модели
    models_ok = list_available_models()
    
    # Выводим статус
    environment_ready = print_environment_status(connection_ok, models_ok)
    
    # Завершение
    if environment_ready:
        sys.exit(0)
    else:
        sys.exit(1)