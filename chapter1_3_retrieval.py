"""
Глава 1: RAG - Основы
1.3 Retrieval (Поиск релевантного контекста)

Этот модуль реализует компонент для поиска релевантных документов.
Использует TF-IDF для векторизации и cosine similarity для поиска.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple


# ============================================================================
# ФУНКЦИИ РАСЧЁТА СХОДСТВА
# ============================================================================

def calculate_cosine_similarity(text1: str, text2: str) -> float:
    """
    Вычисляет cosine similarity между двумя текстами используя TF-IDF.
    
    Args:
        text1 (str): Первый текст
        text2 (str): Второй текст
    
    Returns:
        float: Оценка сходства от 0.0 до 1.0
    """
    vectorizer = TfidfVectorizer(
        stop_words='english',
        use_idf=True,
        norm='l2',
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    
    # Подгоняем и трансформируем тексты в TF-IDF векторы
    tfidf = vectorizer.fit_transform([text1, text2])
    
    # Вычисляем cosine similarity
    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])
    
    return similarity[0][0]


# ============================================================================
# ФУНКЦИИ ПОИСКА
# ============================================================================

def find_best_match(query: str, documents: List[str]) -> Tuple[float, str, int]:
    """
    Находит документ с наибольшим сходством с запросом.
    
    Args:
        query (str): Поисковый запрос
        documents (list): Список документов для поиска
    
    Returns:
        tuple: (лучший_скор, лучший_документ, индекс)
    """
    best_score = 0
    best_document = None
    best_index = -1
    
    for index, doc in enumerate(documents):
        current_score = calculate_cosine_similarity(query, doc)
        if current_score > best_score:
            best_score = current_score
            best_document = doc
            best_index = index
    
    return best_score, best_document, best_index


def find_top_k_matches(query: str, documents: List[str], k: int = 3) -> List[Tuple[float, str, int]]:
    """
    Находит k документов с наибольшим сходством.
    
    Args:
        query (str): Поисковый запрос
        documents (list): Список документов
        k (int): Количество результатов
    
    Returns:
        list: Список кортежей [(скор, документ, индекс), ...] 
              отсортированный по убыванию скора
    """
    scores = []
    
    for index, doc in enumerate(documents):
        score = calculate_cosine_similarity(query, doc)
        scores.append((score, doc, index))
    
    # Сортируем по скору в убывающем порядке и берём топ k
    sorted_scores = sorted(scores, key=lambda x: x[0], reverse=True)
    return sorted_scores[:k]


# ============================================================================
# БАЗА ДАННЫХ (ПРИМЕРЫ)
# ============================================================================

def get_sample_documents() -> List[str]:
    """
    Возвращает примеры документов про RAG.
    
    Returns:
        list: Список документов
    """
    return [
        "RAG (Retrieval-Augmented Generation) - это техника, которая объединяет поиск релевантных документов с генерацией текста на основе языковой модели.",
        
        "Retrieval component в RAG системе используется для поиска наиболее релевантных фрагментов из базы знаний, которые затем передаются генератору.",
        
        "TF-IDF (Term Frequency-Inverse Document Frequency) - это статистический метод для определения важности слова в документе относительно всей коллекции документов.",
        
        "Cosine similarity измеряет косинус угла между двумя векторами в многомерном пространстве и используется для определения сходства между текстами.",
        
        "Embedding векторы - это численные представления текста, которые захватывают семантическое значение и используются для сравнения текстов.",
        
        "LLM (Large Language Model) - это большая нейронная сеть, обученная на огромных объёмах текстовых данных для генерации человекоподобного текста.",
        
        "Vector store - это специализированная база данных для хранения и поиска векторных представлений документов."
    ]


# ============================================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================================

def example_single_match():
    """
    Пример 1: Поиск одного наиболее похожего документа
    """
    print("\n" + "="*80)
    print("ПРИМЕР 1: Поиск одного наиболее похожего документа")
    print("="*80)
    
    db_records = get_sample_documents()
    query = "define a rag store"
    
    print(f"\n🔍 Поисковый запрос: '{query}'\n")
    
    # Находим лучшее совпадение
    best_similarity_score, best_matching_record, best_index = find_best_match(query, db_records)
    
    print(f"✅ Найден документ #{best_index + 1}")
    print(f"📊 Оценка сходства: {best_similarity_score:.4f}")
    print(f"\n📄 Найденный документ:")
    print(f"   {best_matching_record}")


def example_top_k_matches():
    """
    Пример 2: Поиск top-3 документов
    """
    print("\n" + "="*80)
    print("ПРИМЕР 2: Поиск top-3 документов")
    print("="*80)
    
    db_records = get_sample_documents()
    query2 = "How does similarity between documents work?"
    top_matches = find_top_k_matches(query2, db_records, k=3)
    
    print(f"\n🔍 Поисковый запрос: '{query2}'\n")
    print(f"📊 Найденные документы (топ-3):\n")
    
    for rank, (score, doc, idx) in enumerate(top_matches, 1):
        print(f"{rank}. Индекс: {idx + 1}, Скор: {score:.4f}")
        print(f"   {doc[:70]}...\n")


def example_full_rag_process():
    """
    Пример 3: Полный RAG процесс (Retrieval + Generation)
    
    Внимание: Для этого примера нужна функция call_llm_with_full_text
    из chapter1_2_generator.py
    """
    print("\n" + "="*80)
    print("ПРИМЕР 3: Полный RAG процесс (Retrieval)")
    print("="*80)
    
    db_records = get_sample_documents()
    
    # Исходный запрос
    user_query = "What is the purpose of retrieval in RAG?"
    print(f"\n👤 Пользовательский запрос: '{user_query}'\n")
    
    # Этап 1: RETRIEVAL - поиск релевантного контекста
    print("[ЭТАП 1] Retrieval - поиск контекста...")
    best_score, best_record, best_idx = find_best_match(user_query, db_records)
    print(f"✅ Найден документ #{best_idx + 1} со скором {best_score:.4f}")
    print(f"Контекст: {best_record[:60]}...\n")
    
    # Этап 2: AUGMENTATION - обогащение промпта контекстом
    print("[ЭТАП 2] Augmentation - обогащение промпта...")
    augmented_input = f"{user_query}\n\nРелевантный контекст: {best_record}"
    print(f"✅ Обогащённый запрос создан\n")
    
    # Этап 3: GENERATION - генерация ответа
    print("[ЭТАП 3] Generation - для полного RAG используйте chapter1_2_generator.py")


def example_multiple_sources():
    """
    Пример 4: RAG с множественными источниками
    """
    print("\n" + "="*80)
    print("ПРИМЕР 4: RAG с множественными источниками")
    print("="*80)
    
    db_records = get_sample_documents()
    query_multi = "explain embeddings and vectors"
    top_3 = find_top_k_matches(query_multi, db_records, k=3)
    
    print(f"\n👤 Пользовательский запрос: '{query_multi}'\n")
    print("[Retrieval] Собираю релевантный контекст из 3 источников...\n")
    
    # Объединяем контекст
    contexts = []
    for rank, (score, doc, idx) in enumerate(top_3, 1):
        contexts.append(f"Источник {rank}: {doc}")
        print(f"{rank}. Скор: {score:.4f}")
        print(f"   {doc[:60]}...\n")
    
    print("[Готово] Контекст собран для передачи генератору")


# ============================================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("\n📚 RETRIEVAL (ПОИСК) - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    
    # Пример 1: Поиск одного документа
    example_single_match()
    
    # Пример 2: Поиск top-3
    example_top_k_matches()
    
    # Пример 3: Полный RAG процесс (retrieval часть)
    example_full_rag_process()
    
    # Пример 4: Multiple sources
    example_multiple_sources()
    
    print("\n✅ Все примеры выполнены!")