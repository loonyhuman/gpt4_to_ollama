"""
Глава 1: RAG - Основы
1.5 Трансформеры и архитектура (Advanced RAG)

Этот модуль содержит production-ready классы для реализации полной RAG системы.
Включает: RetrievalComponent, GeneratorComponent, RAGPipeline.
"""

import requests
from typing import List, Tuple, Optional, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================================
# RETRIEVAL КОМПОНЕНТ
# ============================================================================

class RetrievalComponent:
    """
    Модульный компонент для поиска релевантных документов.
    Поддерживает разные методы: keyword, vector-based, indexed.
    
    Атрибуты:
        method (str): Метод поиска ('keyword', 'vector', 'indexed')
        documents (list): Список документов для поиска
        vectorizer: TfidfVectorizer для векторного поиска
        tfidf_matrix: Матрица TF-IDF векторов
    """
    
    def __init__(self, method: str = "vector"):
        """
        Инициализирует компонент retrieval.
        
        Args:
            method (str): Метод поиска ('keyword', 'vector', 'indexed')
        
        Raises:
            ValueError: Если метод не поддерживается
        """
        if method not in ["keyword", "vector", "indexed"]:
            raise ValueError(f"Unknown method: {method}")
        
        self.method = method
        
        # Инициализируем компоненты только если необходимо
        if self.method in ["vector", "indexed"]:
            self.vectorizer = TfidfVectorizer(
                stop_words='english',
                use_idf=True,
                norm='l2',
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            self.tfidf_matrix = None
        
        self.documents = []
    
    def fit(self, documents: List[str]) -> None:
        """
        Подгоняет компонент на наборе документов.
        
        Args:
            documents (list): Список документов для индексирования
        """
        self.documents = documents
        
        if self.method in ["vector", "indexed"]:
            self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        
        print(f"✅ RetrievalComponent fitted с {len(documents)} документами")
    
    def retrieve(self, query: str, k: int = 3) -> List[Tuple[float, str, int]]:
        """
        Извлекает k самых релевантных документов.
        
        Args:
            query (str): Поисковый запрос
            k (int): Количество документов для возврата
        
        Returns:
            list: Список [(score, document, index), ...] отсортированный по скору
        """
        if self.method == "keyword":
            return self._keyword_search(query, k)
        elif self.method in ["vector", "indexed"]:
            return self._vector_search(query, k)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _keyword_search(self, query: str, k: int) -> List[Tuple[float, str, int]]:
        """
        Простой поиск по ключевым словам.
        
        Args:
            query (str): Поисковый запрос
            k (int): Количество результатов
        
        Returns:
            list: Результаты поиска
        """
        query_keywords = set(query.lower().split())
        scores = []
        
        for idx, doc in enumerate(self.documents):
            doc_keywords = set(doc.lower().split())
            # Считаем пересечение ключевых слов
            common_keywords = query_keywords & doc_keywords
            score = len(common_keywords) / len(query_keywords) if query_keywords else 0
            scores.append((score, doc, idx))
        
        # Сортируем по скору в убывающем порядке
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:k]
    
    def _vector_search(self, query: str, k: int) -> List[Tuple[float, str, int]]:
        """
        Векторный поиск на основе TF-IDF и cosine similarity.
        
        Args:
            query (str): Поисковый запрос
            k (int): Количество результатов
        
        Returns:
            list: Результаты поиска
        """
        query_tfidf = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_tfidf, self.tfidf_matrix)
        
        # Получаем индексы в порядке убывания сходства
        top_indices = similarities[0].argsort()[::-1][:k]
        
        results = []
        for idx in top_indices:
            results.append((similarities[0][idx], self.documents[idx], int(idx)))
        
        return results


# ============================================================================
# GENERATOR КОМПОНЕНТ
# ============================================================================

class GeneratorComponent:
    """
    Компонент для генерации текста через Ollama.
    
    Атрибуты:
        ollama_url (str): URL для подключения к Ollama API
        model (str): Название модели
        temperature (float): Параметр температуры (0.0-1.0)
        timeout (int): Таймаут для запросов в секундах
    """
    
    def __init__(self, 
                 ollama_url: str = "http://localhost:11434/api/generate",
                 model: str = "gemma2:9b",
                 temperature: float = 0.1,
                 timeout: int = 120):
        """
        Инициализирует компонент генерации.
        
        Args:
            ollama_url (str): URL API Ollama
            model (str): Название модели
            temperature (float): Температура генерации
            timeout (int): Таймаут в секундах
        """
        self.ollama_url = ollama_url
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
    
    def generate(self, prompt: str, system_message: Optional[str] = None) -> str:
        """
        Генерирует текст на основе промпта.
        
        Args:
            prompt (str): Основной промпт
            system_message (str): Опциональное системное сообщение
        
        Returns:
            str: Сгенерированный текст
        """
        if system_message:
            full_prompt = f"{system_message}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        data = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {"temperature": self.temperature}
        }
        
        try:
            response = requests.post(self.ollama_url, json=data, timeout=self.timeout)
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                return f"Error: HTTP {response.status_code}"
        
        except Exception as e:
            return f"Error: {str(e)}"


# ============================================================================
# RAG PIPELINE
# ============================================================================

class RAGPipeline:
    """
    Полный RAG пайплайн, интегрирующий retrieval и generation.
    
    Атрибуты:
        retriever (RetrievalComponent): Компонент поиска
        generator (GeneratorComponent): Компонент генерации
        system_message (str): Системный промпт для генератора
    """
    
    def __init__(self, 
                 retrieval_method: str = "vector",
                 generator_config: Optional[Dict[str, Any]] = None):
        """
        Инициализирует RAG пайплайн.
        
        Args:
            retrieval_method (str): Метод поиска ('keyword', 'vector', 'indexed')
            generator_config (dict): Конфигурация генератора
        """
        self.retriever = RetrievalComponent(method=retrieval_method)
        
        if generator_config is None:
            generator_config = {}
        
        self.generator = GeneratorComponent(**generator_config)
        self.system_message = (
            "You are an expert in machine learning and artificial intelligence. "
            "Provide clear, detailed explanations with examples when appropriate."
        )
    
    def setup(self, documents: List[str]) -> None:
        """
        Инициализирует пайплайн с документами.
        
        Args:
            documents (list): Список документов для индексирования
        """
        self.retriever.fit(documents)
        print(f"✅ RAGPipeline готова с {len(documents)} документами")
    
    def process_query(self, query: str, k: int = 3) -> Dict[str, Any]:
        """
        Обрабатывает запрос через полный RAG цикл.
        
        Args:
            query (str): Пользовательский запрос
            k (int): Количество документов для retrieval
        
        Returns:
            dict: Результаты с query, retrieved_documents, answer
        """
        # Этап 1: Retrieval
        retrieved = self.retriever.retrieve(query, k=k)
        
        # Этап 2: Augmentation
        context = "\n".join([f"- {doc}" for score, doc, idx in retrieved])
        augmented_prompt = f"""Based on the following context, answer the query:

Context:
{context}

Query: {query}

Answer:"""
        
        # Этап 3: Generation
        answer = self.generator.generate(augmented_prompt, self.system_message)
        
        return {
            "query": query,
            "retrieved_documents": [(score, doc, idx) for score, doc, idx in retrieved],
            "answer": answer
        }
    
    def set_system_message(self, message: str) -> None:
        """
        Устанавливает системный промпт для генератора.
        
        Args:
            message (str): Новое системное сообщение
        """
        self.system_message = message


# ============================================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================================

def example_basic_rag():
    """
    Пример 1: Базовое использование RAG системы
    """
    print("\n" + "="*80)
    print("ПРИМЕР 1: Базовое использование RAG системы")
    print("="*80)
    
    # Создаём базу документов
    knowledge_base = [
        "RAG (Retrieval-Augmented Generation) combines document retrieval with language model generation.",
        "Retrieval systems use similarity metrics like TF-IDF and cosine similarity.",
        "Large Language Models are neural networks trained on massive text datasets.",
        "Vector embeddings represent text as numerical vectors.",
        "The transformer architecture revolutionized NLP.",
        "Prompt engineering optimizes LLM outputs.",
        "Fine-tuning adapts pre-trained models.",
        "Evaluation metrics include precision, recall, and F1."
    ]
    
    print(f"\n📚 Knowledge Base: {len(knowledge_base)} документов\n")
    
    # Инициализируем RAG
    rag = RAGPipeline(retrieval_method="vector")
    rag.setup(knowledge_base)
    
    # Обрабатываем запрос
    query = "What is RAG and how does it work?"
    result = rag.process_query(query, k=2)
    
    print(f"\n📝 Запрос: {result['query']}\n")
    
    print(f"📚 Найденные документы:")
    for i, (score, doc, idx) in enumerate(result['retrieved_documents'], 1):
        print(f"   {i}. [Score: {score:.4f}] {doc[:60]}...\n")
    
    print(f"🤖 Ответ модели:")
    print(f"   {result['answer'][:150]}...\n")


def example_different_methods():
    """
    Пример 2: Сравнение разных методов retrieval
    """
    print("\n" + "="*80)
    print("ПРИМЕР 2: Сравнение методов retrieval (keyword vs vector)")
    print("="*80)
    
    knowledge_base = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks.",
        "Natural language processing handles text.",
        "Computer vision processes images.",
        "Reinforcement learning learns from rewards."
    ]
    
    query = "How does machine learning work?"
    
    # Метод 1: Keyword
    print("\n[1] KEYWORD METHOD:")
    keyword_rag = RAGPipeline(retrieval_method="keyword")
    keyword_rag.setup(knowledge_base)
    keyword_result = keyword_rag.process_query(query, k=2)
    
    for i, (score, doc, idx) in enumerate(keyword_result['retrieved_documents'], 1):
        print(f"   {i}. [Score: {score:.4f}] {doc[:50]}...")
    
    # Метод 2: Vector
    print("\n[2] VECTOR METHOD:")
    vector_rag = RAGPipeline(retrieval_method="vector")
    vector_rag.setup(knowledge_base)
    vector_result = vector_rag.process_query(query, k=2)
    
    for i, (score, doc, idx) in enumerate(vector_result['retrieved_documents'], 1):
        print(f"   {i}. [Score: {score:.4f}] {doc[:50]}...")


def example_custom_system_prompt():
    """
    Пример 3: RAG с кастомным системным промптом
    """
    print("\n" + "="*80)
    print("ПРИМЕР 3: RAG с кастомным системным промптом")
    print("="*80)
    
    knowledge_base = [
        "RAG combines retrieval and generation",
        "Machine learning requires data",
        "Python is a popular ML language"
    ]
    
    # Создаём RAG с преподавательским стилем
    teacher_rag = RAGPipeline(retrieval_method="vector")
    teacher_rag.setup(knowledge_base)
    
    teacher_system = (
        "You are an ML professor explaining concepts to beginners. "
        "Use simple analogies and keep explanations concise."
    )
    teacher_rag.set_system_message(teacher_system)
    
    query = "Explain machine learning"
    result = teacher_rag.process_query(query, k=1)
    
    print(f"\n🎓 Системный промпт: 'Преподаватель для начинающих'")
    print(f"\n📝 Запрос: {result['query']}")
    print(f"\n🤖 Ответ (преподавательский стиль):")
    print(f"   {result['answer'][:150]}...")


# ============================================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================================

if __name__ == "__main__":
    print("\n" + "🔄 ADVANCED RAG (PRODUCTION-READY) - ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ")
    
    # Пример 1: Базовое использование
    example_basic_rag()
    
    # Пример 2: Разные методы
    example_different_methods()
    
    # Пример 3: Кастомный промпт
    example_custom_system_prompt()
    
    print("\n✅ Все примеры выполнены!")