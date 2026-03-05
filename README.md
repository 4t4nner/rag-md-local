

# 📚 rag-local

**Локальная RAG-система для поиска по Markdown-документам с генерацией промптов для Claude Opus**

Вся обработка — локально на CPU. Никаких API-ключей для поиска. Результат — готовый промпт, который вы вставляете в чат Claude.

```
Ваши .md файлы
       │
       ▼
┌──────────────────────┐
│  ЛОКАЛЬНО (CPU)      │
│                      │
│  Парсинг .md         │
│  Разбиение на чанки  │
│  Эмбеддинги (HF)     │
│  Векторный поиск     │
└──────────┬───────────┘
           │ Топ-N фрагментов
           ▼
┌──────────────────────┐
│  Готовый промпт      │
│  → буфер обмена      │
│  → Ctrl+V в Claude   │
└──────────────────────┘
```

## Возможности

- 🔍 **Семантический поиск** по коллекции `.md` файлов
- 🧠 **Умное разбиение** — по заголовкам Markdown с сохранением иерархии
- 📋 **Автокопирование** готового промпта в буфер обмена
- 🖥️ **Только CPU** — не нужен GPU

## Быстрый старт

### 1. Клонирование и установка

```bash
git clone git@github.com:4t4nner/rag-md-local.git
cd rag-local

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
# pip install torch --index-url https://download.pytorch.org/whl/cpu # 
pip install -r requirements.txt
```

### 2. Добавьте документы

```bash
cp ~/ваши-заметки/*.md ./documents/
```

Поддерживаются вложенные папки:

```
documents/
├── guide.md
├── api-reference.md
└── notes/
    └── meeting.md
```

### 3. Создайте индекс

```bash
python indexer.py
```

Первый запуск скачает embedding-модель (~1 GB). Индексация коллекции занимает 1–3 минуты.

### 4. Запустите

```bash
python app.py
```

## Использование

```
❯ Как настроить аутентификацию через OAuth?

┌─────────────────────────────────────────────────────────┐
│  #  │ Источник           │ Раздел           │ Релев.    │
├─────────────────────────────────────────────────────────┤
│  1  │ auth/oauth.md      │ Настройка OAuth  │ 87.3%     │
│  2  │ auth/oauth.md      │ Примеры          │ 81.1%     │
│  3  │ config/security.md │ Провайдеры       │ 74.5%     │
└─────────────────────────────────────────────────────────┘

✓ Промпт скопирован в буфер обмена!
  Вставьте его в чат Claude Opus (Ctrl+V)
```

### Команды

| Команда | Описание |
|---|---|
| `любой текст` | Поиск + формирование промпта + копирование |
| `/search текст` | Только поиск, без промпта |
| `/show N` | Показать полный текст фрагмента N |
| `/reindex` | Переиндексировать документы |
| `/quit` | Выход |

## Структура проекта

```
rag-local/
├── documents/           # ваши .md файлы
├── vectorstore/         # индекс (создаётся автоматически)
├── config.py            # конфигурация
├── indexer.py           # парсинг и индексация
├── search.py            # поисковый движок
├── app.py               # интерактивный интерфейс
└── requirements.txt
```

## Конфигурация

Все настройки — в `config.py`:

```python
class Config:
    DOCS_DIR = Path("./documents")
    VECTORSTORE_DIR = Path("./vectorstore")

    EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 150

    TOP_K = 7
    SIMILARITY_THRESHOLD = 0.3
    MAX_CONTEXT_CHARS = 12000
```

### Выбор embedding-модели

| Модель | RAM | Качество | Языки |
|---|---|---|---|
| `cointegrated/rubert-tiny2` | ~120 MB | ★★★☆☆ | RU |
| `paraphrase-multilingual-MiniLM-L12-v2` | ~500 MB | ★★★☆☆ | Multi |
| **`intfloat/multilingual-e5-base`** | ~1 GB | ★★★★☆ | Multi |
| `intfloat/multilingual-e5-large` | ~2 GB | ★★★★★ | Multi |
| `BAAI/bge-base-en-v1.5` | ~500 MB | ★★★★☆ | EN |

Смена модели: измените `EMBEDDING_MODEL` в `config.py` → запустите `python indexer.py`.

## Как это работает

| Компонент | Что делает |
|---|---|
| **Разбиение по заголовкам** | Фрагменты совпадают со смысловыми блоками документа |
| **Хлебные крошки** (`h1 > h2 > h3`) | Claude видит контекст: из какого раздела фрагмент |
| **Перекрытие чанков** | Смысл не теряется на границах фрагментов |
| **Cosine similarity + порог** | Нерелевантные фрагменты отсеиваются |
| **`<context>` в промпте** | Claude Opus точно отделяет контекст от вопроса |
| **Автокопирование** | Один шаг: ввели вопрос → вставили в чат |

## Обновление документов

```bash
# Из командной строки
python indexer.py

# Или прямо из приложения
❯ /reindex
```

## Требования

- Python 3.10+
- ~1–2 GB RAM (зависит от модели)
- Linux / macOS / Windows
- Для автокопирования на Linux: `xclip` (`sudo apt install xclip`)

## Зависимости

```
sentence-transformers
chromadb
rich
pypandoc-binary
```

## Лицензия

GNU GENERAL PUBLIC LICENSE