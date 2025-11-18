# Python файлы для Главы 1: RAG

## 📝 Введение

Эти классические Python файлы (`.py`) представляют собой то же содержимое, что и Jupyter ноутбуки, но в стандартном Python синтаксисе. Это полезно для:

- **Изучения синтаксиса Python** - Видите обычный код с классами, функциями, type hints
- **Интеграции в проекты** - Легко импортировать функции и классы
- **Production использования** - Готовый к развертыванию код
- **Версионирования** - Удобнее хранить в git
- **IDE разработки** - Лучше работает с VSCode, PyCharm и т.д.

---

## 📂 Структура файлов

```
chapter1/
├── chapter1_1_environment.py     # Установка окружения
├── chapter1_2_generator.py       # Генератор (LLM)
├── chapter1_3_retrieval.py       # Поиск документов
├── chapter1_4_evaluation.py      # Метрики качества
├── chapter1_5_advanced_rag.py    # Production классы
└── PYTHON_GUIDE.md              # Этот файл
```

---

## 🚀 Как запустить

### Вариант 1: Запустить файл целиком

```bash
# Запустить примеры из 1.1
python chapter1_1_environment.py

# Запустить примеры из 1.2
python chapter1_2_generator.py

# И т.д.
python chapter1_3_retrieval.py
python chapter1_4_evaluation.py
python chapter1_5_advanced_rag.py
```

### Вариант 2: Импортировать функции в свой код

```python
# В your_script.py
from chapter1_2_generator import ollama_generate, call_llm_with_full_text

# Используем функцию
response = ollama_generate("Hello, world!")
print(response)
```

### Вариант 3: Импортировать классы

```python
# В your_script.py
from chapter1_5_advanced_rag import RAGPipeline

# Создаём RAG систему
rag = RAGPipeline(retrieval_method="vector")
rag.setup(my_documents)
result = rag.process_query("My question")
print(result["answer"])
```

---

## 📚 Содержимое каждого файла

### 1. `chapter1_1_environment.py`

**Назначение:** Проверка и настройка окружения для работы с Ollama

**Основные функции:**
```python
def test_ollama_connection() -> bool
def list_available_models() -> bool
def print_environment_status(connection_ok, models_ok) -> bool
```

**Использование:**
```python
from chapter1_1_environment import test_ollama_connection

if test_ollama_connection():
    print("✅ Ready to work!")
else:
    print("❌ Setup Ollama first")
```

**Запуск примеров:**
```bash
python chapter1_1_environment.py
```

---

### 2. `chapter1_2_generator.py`

**Назначение:** Генерация текста через локальный Ollama

**Основные функции:**
```python
def ollama_generate(prompt, temperature=0.1, model="gemma2:9b") -> str

def call_llm_with_full_text(text_input, system_prompt=None) -> str

def print_formatted_response(response, title="Response", width=80) -> None
```

**Примеры использования:**
```python
from chapter1_2_generator import ollama_generate, call_llm_with_full_text

# Простая генерация
answer = ollama_generate("What is AI?")

# С системным промптом
answer = call_llm_with_full_text(
    ["Define RAG"],
    system_prompt="You are an ML expert"
)
```

**Запуск примеров:**
```bash
python chapter1_2_generator.py
```

---

### 3. `chapter1_3_retrieval.py`

**Назначение:** Поиск релевантных документов

**Основные функции:**
```python
def calculate_cosine_similarity(text1: str, text2: str) -> float

def find_best_match(query: str, documents: List[str]) -> Tuple[float, str, int]

def find_top_k_matches(query: str, documents: List[str], k: int) -> List[Tuple[float, str, int]]

def get_sample_documents() -> List[str]
```

**Примеры использования:**
```python
from chapter1_3_retrieval import find_best_match, find_top_k_matches

documents = ["RAG is...", "Machine learning is..."]

# Найти лучший документ
score, doc, idx = find_best_match("What is RAG?", documents)

# Найти топ-3
results = find_top_k_matches("ML concepts", documents, k=3)
for score, doc, idx in results:
    print(f"Score: {score:.4f}, Doc: {doc}")
```

**Запуск примеров:**
```bash
python chapter1_3_retrieval.py
```

---

### 4. `chapter1_4_evaluation.py`

**Назначение:** Метрики оценки качества RAG системы

**Основные функции:**
```python
def calculate_precision(retrieved_indices: List[int], relevant_indices: List[int]) -> float

def calculate_recall(retrieved_indices: List[int], relevant_indices: List[int]) -> float

def calculate_f1_score(precision: float, recall: float) -> float

def calculate_mean_average_precision(...) -> float

def evaluate_response_quality(response: str) -> Dict[str, Any]

def print_retrieval_metrics(precision, recall, f1, map_score) -> None

def print_quality_metrics(metrics: Dict) -> None
```

**Примеры использования:**
```python
from chapter1_4_evaluation import (
    calculate_precision,
    calculate_recall,
    calculate_f1_score
)

retrieved = [0, 1, 3]  # Найдены документы 0, 1, 3
relevant = [0, 1, 2]   # Релевантны документы 0, 1, 2

precision = calculate_precision(retrieved, relevant)  # 2/3 = 0.67
recall = calculate_recall(retrieved, relevant)        # 2/3 = 0.67
f1 = calculate_f1_score(precision, recall)           # 0.67
```

**Запуск примеров:**
```bash
python chapter1_4_evaluation.py
```

---

### 5. `chapter1_5_advanced_rag.py`

**Назначение:** Production-ready классы для полной RAG системы

**Основные классы:**

#### RetrievalComponent
```python
class RetrievalComponent:
    def __init__(self, method: str = "vector")
    def fit(self, documents: List[str]) -> None
    def retrieve(self, query: str, k: int = 3) -> List[Tuple[float, str, int]]
```

#### GeneratorComponent
```python
class GeneratorComponent:
    def __init__(self, ollama_url: str, model: str, temperature: float, timeout: int)
    def generate(self, prompt: str, system_message: Optional[str]) -> str
```

#### RAGPipeline
```python
class RAGPipeline:
    def __init__(self, retrieval_method: str = "vector", generator_config: Dict)
    def setup(self, documents: List[str]) -> None
    def process_query(self, query: str, k: int = 3) -> Dict[str, Any]
    def set_system_message(self, message: str) -> None
```

**Примеры использования:**

```python
from chapter1_5_advanced_rag import RAGPipeline

# Создание RAG системы
rag = RAGPipeline(retrieval_method="vector")

# Подготовка документов
documents = [
    "RAG combines retrieval and generation",
    "Machine learning uses data",
    "Python is great for ML"
]

# Инициализация
rag.setup(documents)

# Обработка запроса
result = rag.process_query("What is RAG?", k=2)
print(f"Query: {result['query']}")
print(f"Retrieved: {len(result['retrieved_documents'])} docs")
print(f"Answer: {result['answer']}")
```

**С кастомной конфигурацией:**
```python
# Создание с custom параметрами
rag = RAGPipeline(
    retrieval_method="keyword",  # keyword или vector
    generator_config={
        "model": "mistral:7b",
        "temperature": 0.5,
        "timeout": 60
    }
)

# Смена системного промпта
rag.set_system_message("You are a friendly teacher")
```

**Запуск примеров:**
```bash
python chapter1_5_advanced_rag.py
```

---

## 🔑 Ключевые концепции Python синтаксиса

### 1. Docstrings (Документация функций)
```python
def my_function(arg1: str, arg2: int) -> str:
    """
    Краткое описание.
    
    Подробное описание функции.
    
    Args:
        arg1 (str): Описание первого аргумента
        arg2 (int): Описание второго аргумента
    
    Returns:
        str: Что возвращает функция
    """
    return arg1 * arg2
```

### 2. Type Hints (Указание типов)
```python
# Без type hints
def add(a, b):
    return a + b

# С type hints (современный Python 3.9+)
def add(a: int, b: int) -> int:
    return a + b

# Для сложных типов
from typing import List, Dict, Tuple, Optional

def process(items: List[str], config: Dict[str, Any]) -> Tuple[str, int]:
    pass
```

### 3. Классы и наследование
```python
class BaseComponent:
    """Базовый класс компонента."""
    
    def __init__(self, name: str):
        self.name = name
    
    def process(self, data):
        raise NotImplementedError()


class MyComponent(BaseComponent):
    """Наследуемся от BaseComponent."""
    
    def process(self, data):
        return f"Processing {data}"
```

### 4. Контекстные менеджеры (with)
```python
# Автоматическое управление ресурсами
with open("file.txt", "r") as f:
    content = f.read()
# Файл автоматически закроется

# Можно создать свой контекстный менеджер
class Timer:
    def __enter__(self):
        import time
        self.start = time.time()
        return self
    
    def __exit__(self, *args):
        print(f"Elapsed: {time.time() - self.start}s")

with Timer():
    # Ваш код здесь
    pass
```

### 5. Обработка исключений
```python
try:
    result = risky_function()
except ConnectionError as e:
    print(f"Connection failed: {e}")
except Exception as e:
    print(f"Unknown error: {e}")
else:
    print("Success!")
finally:
    cleanup()  # Выполнится в любом случае
```

---

## 📋 Структура типичного модуля

```python
"""
Модуль: Краткое описание

Подробное описание модуля и его назначения.
"""

# ============================================================================
# ИМПОРТЫ
# ============================================================================
import os
from typing import List, Dict
import requests

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================
API_URL = "http://localhost:11434/api/generate"
TIMEOUT = 120

# ============================================================================
# ФУНКЦИИ
# ============================================================================

def function1(arg: str) -> str:
    """Описание функции."""
    return arg.upper()

def function2(items: List[str]) -> Dict[str, int]:
    """Описание функции."""
    return {item: len(item) for item in items}

# ============================================================================
# КЛАССЫ
# ============================================================================

class MyClass:
    """Описание класса."""
    
    def __init__(self, name: str):
        self.name = name
    
    def method(self) -> str:
        """Описание метода."""
        return self.name

# ============================================================================
# ПРИМЕРЫ И ДЕМОНСТРАЦИЯ
# ============================================================================

def example_basic():
    """Пример использования."""
    print("Пример 1")

def example_advanced():
    """Продвинутый пример."""
    print("Пример 2")

# ============================================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("Running examples...")
    example_basic()
    example_advanced()
```

---

## 🎯 Порядок изучения

### День 1: Основы синтаксиса
- Прочитайте `chapter1_1_environment.py`
- Поймите структуру docstrings и type hints
- Запустите файл: `python chapter1_1_environment.py`

### День 2: Функции и импорты
- Изучите `chapter1_2_generator.py`
- Поймите, как работают функции с default аргументами
- Попробуйте импортировать функцию: `from chapter1_2_generator import ollama_generate`

### День 3: Функции с type hints
- Изучите `chapter1_3_retrieval.py`
- Обратите внимание на `List[str]`, `Tuple[float, str, int]`
- Запустите примеры

### День 4: Функции метрик
- Изучите `chapter1_4_evaluation.py`
- Обратите внимание на Dict, Any type hints
- Понимайте логику вычисления метрик

### День 5: Классы и архитектура
- Изучите `chapter1_5_advanced_rag.py`
- Поймите структуру класса `__init__`, методы, документация
- Обратите внимание на инкапсуляцию и модульность

---

## 🔧 Типичные задачи

### 1. Добавить новую функцию

```python
# В конец chapter1_2_generator.py добавьте:

def generate_with_context(query: str, context: str) -> str:
    """
    Генерирует ответ используя контекст.
    
    Args:
        query (str): Вопрос пользователя
        context (str): Релевантный контекст
    
    Returns:
        str: Сгенерированный ответ
    """
    prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
    return ollama_generate(prompt)

# Тестируем
if __name__ == "__main__":
    result = generate_with_context(
        "What is RAG?",
        "RAG combines retrieval and generation"
    )
    print(result)
```

### 2. Создать новый класс

```python
# В chapter1_5_advanced_rag.py добавьте:

class CachingRetrievalComponent(RetrievalComponent):
    """Retrieval с кэшированием результатов."""
    
    def __init__(self, method: str = "vector"):
        super().__init__(method)
        self.cache = {}
    
    def retrieve(self, query: str, k: int = 3):
        """Retrieval с кэшем."""
        if query in self.cache:
            print("📦 Using cached results")
            return self.cache[query]
        
        results = super().retrieve(query, k)
        self.cache[query] = results
        return results
```

### 3. Расширить класс RAGPipeline

```python
# Добавьте метод к RAGPipeline:

def evaluate_answer(self, query: str, answer: str, ground_truth: str) -> Dict[str, float]:
    """
    Оценивает качество ответа.
    """
    from chapter1_4_evaluation import calculate_f1_score
    
    # Ваша логика оценки
    return {"quality_score": 0.85}

# Используем
rag = RAGPipeline()
rag.setup(documents)
result = rag.process_query("Question")

metrics = rag.evaluate_answer(
    query="Question",
    answer=result["answer"],
    ground_truth="Expected answer"
)
```

---

## 📌 Best Practices

### 1. Всегда используйте type hints
```python
# ❌ Bad
def process(data):
    return data * 2

# ✅ Good
def process(data: int) -> int:
    return data * 2
```

### 2. Документируйте функции и классы
```python
# ✅ Good
def calculate_score(values: List[float]) -> float:
    """
    Вычисляет средний скор.
    
    Args:
        values: Список значений для усреднения
    
    Returns:
        Средний скор
    """
    return sum(values) / len(values)
```

### 3. Используйте константы
```python
# ❌ Bad
response = requests.post("http://localhost:11434/api/generate", json=data)

# ✅ Good
OLLAMA_URL = "http://localhost:11434/api/generate"
response = requests.post(OLLAMA_URL, json=data)
```

### 4. Обрабатывайте ошибки
```python
# ✅ Good
try:
    response = requests.post(url, json=data, timeout=timeout)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
except requests.exceptions.Timeout:
    print("Request timed out")
except Exception as e:
    print(f"Unexpected error: {e}")
```

---

## 📖 Дополнительные ресурсы

- **Python документация:** https://docs.python.org/3/
- **Type hints (PEP 484):** https://www.python.org/dev/peps/pep-0484/
- **Docstring стиль (Google):** https://google.github.io/styleguide/pyguide.html
- **Python Best Practices:** https://pep8.org/

---

## ✅ Checklist для изучения

- [ ] Запустил все 5 файлов `python chapter1_X_*.py`
- [ ] Понимаю структуру docstrings
- [ ] Знаю, что такое type hints
- [ ] Могу импортировать функцию из одного модуля в другой
- [ ] Знаю, что такое классы и как их использовать
- [ ] Могу написать свою функцию с правильным синтаксисом
- [ ] Могу создать простой класс
- [ ] Понимаю разницу между функциями и методами классов

---

**Готово! Теперь вы можете комфортно работать с классическими Python файлами! 🚀**

*Версия: 1.0*  
*Дата: November 12, 2025*