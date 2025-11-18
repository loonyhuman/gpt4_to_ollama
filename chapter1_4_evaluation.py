"""
Глава 1: RAG - Основы
1.4 Evaluation (Оценка качества RAG системы)

Этот модуль реализует метрики для оценки качества RAG системы.
Включает: Precision, Recall, F1, MAP и оценку качества ответов.
"""

from typing import List, Tuple, Dict, Any


# ============================================================================
# МЕТРИКИ ОЦЕНКИ RETRIEVAL КОМПОНЕНТА
# ============================================================================

def calculate_precision(retrieved_indices: List[int], relevant_indices: List[int]) -> float:
    """
    Вычисляет Precision (точность).
    Доля релевантных документов среди найденных.
    
    Precision = |retrieved ∩ relevant| / |retrieved|
    
    Args:
        retrieved_indices (list): Индексы найденных документов
        relevant_indices (list): Индексы релевантных документов
    
    Returns:
        float: Precision score (0.0 - 1.0)
    """
    if len(retrieved_indices) == 0:
        return 0.0
    
    correct = len(set(retrieved_indices) & set(relevant_indices))
    precision = correct / len(retrieved_indices)
    return precision


def calculate_recall(retrieved_indices: List[int], relevant_indices: List[int]) -> float:
    """
    Вычисляет Recall (полноту).
    Доля найденных релевантных документов от всех релевантных.
    
    Recall = |retrieved ∩ relevant| / |relevant|
    
    Args:
        retrieved_indices (list): Индексы найденных документов
        relevant_indices (list): Индексы релевантных документов
    
    Returns:
        float: Recall score (0.0 - 1.0)
    """
    if len(relevant_indices) == 0:
        return 0.0
    
    correct = len(set(retrieved_indices) & set(relevant_indices))
    recall = correct / len(relevant_indices)
    return recall


def calculate_f1_score(precision: float, recall: float) -> float:
    """
    Вычисляет F1 скор (гармоническое среднее).
    
    F1 = 2 * (precision * recall) / (precision + recall)
    
    Args:
        precision (float): Precision score
        recall (float): Recall score
    
    Returns:
        float: F1 score (0.0 - 1.0)
    """
    if precision + recall == 0:
        return 0.0
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def calculate_mean_average_precision(
    retrieved_scores: List[Tuple[float, str, int]], 
    relevant_indices: List[int], 
    k: int = 5
) -> float:
    """
    Вычисляет Mean Average Precision (среднюю точность).
    Полезна когда порядок результатов важен.
    
    Args:
        retrieved_scores (list): Список (score, doc, index)
        relevant_indices (list): Индексы релевантных документов
        k (int): Количество результатов для рассмотрения
    
    Returns:
        float: MAP score (0.0 - 1.0)
    """
    avg_precisions = []
    
    for i in range(1, min(k+1, len(retrieved_scores)+1)):
        top_i = [idx for score, doc, idx in retrieved_scores[:i]]
        relevant_in_top_i = len(set(top_i) & set(relevant_indices))
        
        if relevant_in_top_i > 0:
            precision_at_i = relevant_in_top_i / i
            avg_precisions.append(precision_at_i)
    
    if len(avg_precisions) == 0:
        return 0.0
    
    return sum(avg_precisions) / len(avg_precisions)


# ============================================================================
# МЕТРИКИ ОЦЕНКИ КАЧЕСТВА КОНТЕНТА
# ============================================================================

def evaluate_response_quality(response: str, max_length: int = 500, min_length: int = 20) -> Dict[str, Any]:
    """
    Оценивает качество сгенерированного ответа.
    
    Args:
        response (str): Текст ответа
        max_length (int): Максимальная длина в символах
        min_length (int): Минимальная длина в символах
    
    Returns:
        dict: Словарь с метриками качества
    """
    metrics = {
        "length": len(response),
        "word_count": len(response.split()),
        "sentence_count": len([s for s in response.split('.') if s.strip()]),
        "is_too_short": len(response) < min_length,
        "is_too_long": len(response) > max_length,
        "avg_word_length": sum(len(w) for w in response.split()) / len(response.split()) if response.split() else 0
    }
    return metrics


# ============================================================================
# КОМПЛЕКСНАЯ ОЦЕНКА
# ============================================================================

def print_retrieval_metrics(precision: float, recall: float, f1: float, map_score: float):
    """
    Выводит метрики retrieval в красивом формате.
    
    Args:
        precision (float): Precision score
        recall (float): Recall score
        f1 (float): F1 score
        map_score (float): MAP score
    """
    print(f"\n📈 Метрики Retrieval:")
    print(f"   Precision: {precision:.4f} (доля релевантных среди найденных)")
    print(f"   Recall:    {recall:.4f} (доля найденных релевантных)")
    print(f"   F1 Score:  {f1:.4f} (гармоническое среднее)")
    print(f"   MAP@5:     {map_score:.4f} (с учётом порядка)")


def print_quality_metrics(metrics: Dict[str, Any]):
    """
    Выводит метрики качества ответа.
    
    Args:
        metrics (dict): Словарь с метриками
    """
    print(f"\n📊 Метрики качества ответа:")
    print(f"   Длина текста: {metrics['length']} символов")
    print(f"   Количество слов: {metrics['word_count']}")
    print(f"   Количество предложений: {metrics['sentence_count']}")
    print(f"   Средняя длина слова: {metrics['avg_word_length']:.2f} символов")
    print(f"   Текст слишком короткий: {metrics['is_too_short']}")
    print(f"   Текст слишком длинный: {metrics['is_too_long']}")


# ============================================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================================

def example_precision_recall():
    """
    Пример 1: Оценка Precision, Recall, F1
    """
    print("\n" + "="*80)
    print("ПРИМЕР 1: Оценка Precision, Recall, F1")
    print("="*80)
    
    # Тестовые данные
    test_cases = [
        {
            "query": "how to retrieve relevant documents",
            "retrieved": [0, 2, 4],  # Найдены документы с этими индексами
            "relevant": [0, 1, 4, 6]  # Релевантные документы
        },
        {
            "query": "text similarity and embeddings",
            "retrieved": [3, 4, 5],
            "relevant": [3, 4, 5]
        },
        {
            "query": "machine learning and neural networks",
            "retrieved": [7, 9],
            "relevant": [7, 8]
        }
    ]
    
    all_results = []
    
    for test_idx, test_case in enumerate(test_cases, 1):
        query = test_case["query"]
        retrieved = test_case["retrieved"]
        relevant = test_case["relevant"]
        
        print(f"\n[Тест {test_idx}] Запрос: '{query}'")
        print(f"Найдены: {retrieved}, Релевантны: {relevant}")
        
        # Вычисляем метрики
        precision = calculate_precision(retrieved, relevant)
        recall = calculate_recall(retrieved, relevant)
        f1 = calculate_f1_score(precision, recall)
        
        print_retrieval_metrics(precision, recall, f1, 0.0)
        
        all_results.append({
            "query": query,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })
    
    # Итоги
    print(f"\n\n{'='*80}")
    print("📊 ИТОГОВАЯ СТАТИСТИКА")
    print(f"{'='*80}")
    
    avg_precision = sum(r["precision"] for r in all_results) / len(all_results)
    avg_recall = sum(r["recall"] for r in all_results) / len(all_results)
    avg_f1 = sum(r["f1"] for r in all_results) / len(all_results)
    
    print(f"{'Метрика':<15} {'Значение':<10} {'Описание':<50}")
    print("-" * 75)
    print(f"{'Avg Precision':<15} {avg_precision:<10.4f} {'Средняя точность':<50}")
    print(f"{'Avg Recall':<15} {avg_recall:<10.4f} {'Средняя полнота':<50}")
    print(f"{'Avg F1':<15} {avg_f1:<10.4f} {'Средний F1 скор':<50}")


def example_response_quality():
    """
    Пример 2: Оценка качества ответа
    """
    print("\n" + "="*80)
    print("ПРИМЕР 2: Оценка качества ответа")
    print("="*80)
    
    test_response = (
        "RAG is a technique that enhances language models by incorporating "
        "relevant information from external sources. This approach combines "
        "the strengths of retrieval systems with generative models."
    )
    
    print(f"\nОтвет: {test_response}\n")
    
    quality_metrics = evaluate_response_quality(test_response)
    print_quality_metrics(quality_metrics)
    
    overall_quality = "✓ Good" if not (
        quality_metrics['is_too_short'] or quality_metrics['is_too_long']
    ) else "✗ Needs adjustment"
    
    print(f"\n📌 Общая оценка: {overall_quality}")


def example_map_score():
    """
    Пример 3: Оценка Mean Average Precision
    """
    print("\n" + "="*80)
    print("ПРИМЕР 3: Mean Average Precision (с учётом порядка)")
    print("="*80)
    
    # Имитируем результаты поиска с скорами
    retrieved_results = [
        (0.95, "Document about RAG", 0),
        (0.87, "Document about retrieval", 1),
        (0.76, "Document about vectors", 4),
        (0.65, "Document about ML", 5),
        (0.52, "Document about NLP", 7),
    ]
    
    relevant_indices = [0, 1, 4]  # Какие документы релевантны
    
    print(f"\nНайденные документы (порядок важен):")
    for i, (score, doc, idx) in enumerate(retrieved_results, 1):
        is_rel = "✓" if idx in relevant_indices else "✗"
        print(f"   {i}. [{is_rel}] Индекс {idx}, Скор {score:.2f}: {doc}")
    
    map_at_5 = calculate_mean_average_precision(retrieved_results, relevant_indices, k=5)
    
    print(f"\n📊 MAP@5: {map_at_5:.4f}")
    print(f"   (учитывает как точность так и порядок результатов)")


# ============================================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("\n📊 EVALUATION (ОЦЕНКА) - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    
    # Пример 1: Precision, Recall, F1
    example_precision_recall()
    
    # Пример 2: Качество ответа
    example_response_quality()
    
    # Пример 3: MAP score
    example_map_score()
    
    print("\n✅ Все примеры выполнены!")