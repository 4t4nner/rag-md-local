# config.py
from pathlib import Path


class Config:
    # ── Пути ──
    DOCS_DIR = Path("./documents")
    VECTORSTORE_DIR = Path("./vectorstore")

    # ── Embedding модель (локальная, CPU) ──
    # Выбирайте по вашим ресурсам:
    #
    # ~120MB RAM, быстрая, приемлемое качество для русского:
    # EMBEDDING_MODEL = "cointegrated/rubert-tiny2"
    #
    # ~500MB RAM, хороший баланс:
    # EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    #
    # ~1GB RAM, отличное качество для русского и английского:
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

    # ── Разбиение текста ──
    CHUNK_SIZE = 800          # символов в одном фрагменте
    CHUNK_OVERLAP = 150       # перекрытие между фрагментами

    # ── Поиск ──
    TOP_K = 7                 # сколько фрагментов искать
    SIMILARITY_THRESHOLD = 0.3  # минимальная релевантность (0..1)

    # ── Промпт для Claude ──
    MAX_CONTEXT_CHARS = 12000   # макс. размер контекста для вставки в чат