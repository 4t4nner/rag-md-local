# indexer.py
"""
Парсит .md файлы, разбивает на смысловые фрагменты,
создаёт эмбеддинги и сохраняет в ChromaDB.
"""
import pypandoc
import hashlib
import re
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

from config import Config

console = Console()

SUPPORTED_FORMATS = {".md", ".docx", ".html", ".rst", ".tex", ".odt", ".rtf"}


def convert_to_markdown(file_path: Path) -> str:
    """Конвертирует любой поддерживаемый документ в Markdown."""
    suffix = file_path.suffix.lower()

    if suffix == ".md":
        return file_path.read_text(encoding="utf-8")

    format_map = {
        ".docx": "docx",
        ".html": "html",
        ".rst":  "rst",
        ".tex":  "latex",
        ".epub": "epub",
        ".odt":  "odt",
        ".rtf":  "rtf",
    }

    fmt = format_map.get(suffix)
    if fmt:
        return pypandoc.convert_file(str(file_path), "md", format=fmt)

    raise ValueError(f"Неподдерживаемый формат: {suffix}")

def normalize_tables(text: str) -> str:
    """
    Находит таблицы в тексте и превращает их
    в плоские текстовые утверждения.
    """
    lines = text.split("\n")
    result_lines = []
    table_buffer = []
    in_table = False
    table_header = ""

    def flush_table():
        """Превращает накопленную таблицу в текст."""
        nonlocal table_buffer, table_header

        if not table_buffer:
            return

        # Определяем: это таблица сокращений / определений / данных?
        rows = parse_table_rows(table_buffer)

        if rows:
            # Добавляем заголовок секции если был
            if table_header:
                result_lines.append(table_header)
                result_lines.append("")

            for row in rows:
                if len(row) == 2:
                    # Две колонки → "X — это Y" (формат определений)
                    result_lines.append(f"• {row[0].strip()} — {row[1].strip()}")
                elif len(row) >= 3:
                    # Больше колонок → перечисляем
                    result_lines.append(f"• {' | '.join(c.strip() for c in row)}")
                else:
                    result_lines.append(f"• {row[0].strip()}")

            result_lines.append("")

        table_buffer = []
        table_header = ""

    def parse_table_rows(lines: list[str]) -> list[list[str]]:
        """Извлекает строки таблицы из разных форматов."""
        rows = []

        for line in lines:
            stripped = line.strip()

            # Пропускаем разделители
            if re.match(r"^[\s\-\|:=+]+$", stripped):
                continue
            if not stripped:
                continue

            # Формат с | разделителями (стандартный Markdown)
            if "|" in stripped:
                cells = [c.strip() for c in stripped.split("|")]
                cells = [c for c in cells if c]  # убираем пустые
                if cells:
                    rows.append(cells)

            # Формат с пробелами (как в вашем примере)
            else:
                # Ищем колонки: 2+ пробела как разделитель
                cells = re.split(r"\s{2,}", stripped)
                cells = [c.strip() for c in cells if c.strip()]
                if cells:
                    rows.append(cells)

        return rows

    # ── Основной цикл: ищем таблицы в тексте ──

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Обнаружение начала таблицы
        is_separator = bool(re.match(r"^[\s\-\|:=+]{5,}$", stripped))
        is_pipe_row = "|" in stripped and not stripped.startswith("#")
        is_spaced_row = bool(re.search(r"\S\s{2,}\S", stripped))

        if is_separator or is_pipe_row:
            if not in_table:
                in_table = True
                # Предыдущая строка могла быть заголовком таблицы
                if (result_lines
                        and result_lines[-1].strip()
                        and not result_lines[-1].strip().startswith("•")):
                    table_header = result_lines.pop().strip()

            table_buffer.append(line)
            i += 1
            continue

        if in_table and is_spaced_row:
            table_buffer.append(line)
            i += 1
            continue

        if in_table and (not stripped or not is_spaced_row):
            # Таблица кончилась
            flush_table()
            in_table = False

        if not in_table:
            result_lines.append(line)

        i += 1

    # Дочищаем если файл кончился на таблице
    if in_table:
        flush_table()

    return "\n".join(result_lines)

# ─────────────────────────────────────────────
#  Разбиение Markdown на смысловые фрагменты
# ─────────────────────────────────────────────

def parse_markdown_sections(text: str, source: str) -> list[dict]:
    """
    Разбивает .md файл по заголовкам (##, ###),
    сохраняя иерархию заголовков как метаданные.
    """
    text = normalize_tables(text)

    lines = text.split("\n")
    sections = []
    current_h1 = ""
    current_h2 = ""
    current_h3 = ""
    current_lines = []

    def flush():
        content = "\n".join(current_lines).strip()
        if content:
            sections.append({
                "content": content,
                "h1": current_h1,
                "h2": current_h2,
                "h3": current_h3,
                "source": source,
            })

    for line in lines:
        if line.startswith("# ") and not line.startswith("##"):
            flush()
            current_h1 = line[2:].strip()
            current_h2 = ""
            current_h3 = ""
            current_lines = [line]
        elif line.startswith("## ") and not line.startswith("###"):
            flush()
            current_h2 = line[3:].strip()
            current_h3 = ""
            current_lines = [line]
        elif line.startswith("### "):
            flush()
            current_h3 = line[4:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    flush()
    return sections


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Разбивает длинный текст на фрагменты с перекрытием.
    Старается резать по границам абзацев и предложений.
    """
    if len(text) <= chunk_size:
        return [text]

    # Сначала пробуем разбить по абзацам
    paragraphs = re.split(r"\n\n+", text)
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk += ("\n\n" if current_chunk else "") + para
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # Если абзац сам по себе больше chunk_size — режем по предложениям
            if len(para) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current_chunk = ""
                for sent in sentences:
                    if len(current_chunk) + len(sent) + 1 <= chunk_size:
                        current_chunk += (" " if current_chunk else "") + sent
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = sent
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    # Добавляем перекрытие
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-overlap:]
            overlapped.append(prev_tail + " " + chunks[i])
        chunks = overlapped

    return chunks


def process_all_documents() -> list[dict]:
    all_chunks = []

    # ── Изменение 1: ищем все поддерживаемые форматы ──
    all_files = [
        f for f in Config.DOCS_DIR.rglob("*")
        if f.suffix.lower() in SUPPORTED_FORMATS
    ]

    if not all_files:
        console.print(f"[red]Нет документов в {Config.DOCS_DIR}[/red]")
        return []

    console.print(f"Найдено [cyan]{len(all_files)}[/cyan] файлов")

    for doc_file in track(all_files, description="Парсинг файлов"):
        # ── Изменение 2: конвертация вместо прямого чтения ──
        try:
            text = convert_to_markdown(doc_file)
        except Exception as e:
            console.print(f"[red]Ошибка: {doc_file.name}: {e}[/red]")
            continue

        rel_path = str(doc_file.relative_to(Config.DOCS_DIR))

        sections = parse_markdown_sections(text, source=rel_path)

        # Каждую секцию — на чанки нужного размера
        for section in sections:
            chunks = split_into_chunks(
                section["content"],
                Config.CHUNK_SIZE,
                Config.CHUNK_OVERLAP,
            )
            for i, chunk_text in enumerate(chunks):
                # Формируем «хлебные крошки» из заголовков
                breadcrumb = " > ".join(
                    h for h in [section["h1"], section["h2"], section["h3"]] if h
                )

                all_chunks.append({
                    "id": hashlib.md5(
                        f"{rel_path}:{breadcrumb}:{i}".encode()
                    ).hexdigest(),
                    "content": chunk_text,
                    "source": rel_path,
                    "section": breadcrumb,
                    "chunk_index": i,
                })

    console.print(f"Создано [green]{len(all_chunks)}[/green] фрагментов")
    return all_chunks


# ─────────────────────────────────────────────
#  Создание векторного индекса
# ─────────────────────────────────────────────

def build_index():
    """Полный пайплайн: парсинг → эмбеддинги → ChromaDB."""

    # 1. Парсим документы
    chunks = process_all_documents()
    if not chunks:
        return

    # 2. Загружаем модель эмбеддингов
    console.print(f"Загрузка модели [cyan]{Config.EMBEDDING_MODEL}[/cyan]...")
    model = SentenceTransformer(Config.EMBEDDING_MODEL, device="cpu")
    console.print("[green]✓ Модель загружена[/green]")

    # 3. Считаем эмбеддинги
    texts = [c["content"] for c in chunks]

    # Для моделей E5 нужен префикс "passage: "
    if "e5" in Config.EMBEDDING_MODEL.lower():
        texts = [f"passage: {t}" for t in texts]

    console.print("Вычисление эмбеддингов...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True,
    )

    # 4. Сохраняем в ChromaDB
    Config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(Config.VECTORSTORE_DIR))

    # Пересоздаём коллекцию
    try:
        client.delete_collection("documents")
    except Exception:
        pass

    collection = client.create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=[emb.tolist() for emb in embeddings],
        documents=[c["content"] for c in chunks],
        metadatas=[{
            "source": c["source"],
            "section": c["section"],
        } for c in chunks],
    )

    console.print(
        f"[green]✓ Индекс создан:[/green] "
        f"{len(chunks)} фрагментов в {Config.VECTORSTORE_DIR}"
    )


if __name__ == "__main__":
    build_index()