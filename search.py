# search.py
"""
Ищет релевантные фрагменты по запросу.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from config import Config


class SearchEngine:
    def __init__(self):
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL, device="cpu")

        client = chromadb.PersistentClient(path=str(Config.VECTORSTORE_DIR))
        self.collection = client.get_collection("documents")

        count = self.collection.count()
        print(f"Индекс загружен: {count} фрагментов")

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """Поиск по запросу, возвращает список релевантных фрагментов."""
        top_k = top_k or Config.TOP_K

        # Для моделей E5 нужен префикс "query: "
        q = query
        if "e5" in Config.EMBEDDING_MODEL.lower():
            q = f"query: {query}"

        query_embedding = self.model.encode(
            [q], normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Собираем результаты
        items = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            # cosine distance → similarity
            similarity = 1 - distance

            if similarity < Config.SIMILARITY_THRESHOLD:
                continue

            items.append({
                "content": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "section": results["metadatas"][0][i].get("section", ""),
                "similarity": round(similarity, 3),
            })

        return items

    def build_prompt(self, query: str, results: list[dict] = None) -> str:
        """
        Формирует ГОТОВЫЙ промпт для вставки в чат Claude Opus.
        """
        if results is None:
            results = self.search(query)

        if not results:
            return f"По запросу «{query}» ничего не найдено в базе знаний."

        # Собираем контекст, не превышая лимит
        context_parts = []
        total_chars = 0

        for i, r in enumerate(results, 1):
            block = (
                f"[Фрагмент {i} | {r['source']}"
                f"{' | ' + r['section'] if r['section'] else ''}"
                f" | релевантность: {r['similarity']}]\n"
                f"{r['content']}"
            )

            if total_chars + len(block) > Config.MAX_CONTEXT_CHARS:
                break

            context_parts.append(block)
            total_chars += len(block)

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""У меня есть база знаний. Вот релевантные фрагменты по моему вопросу:

<context>
{context}
</context>

Мой вопрос: {query}

Инструкции:
- Отвечай ТОЛЬКО на основе предоставленного контекста
- Если информации недостаточно — скажи об этом прямо
- Ссылайся на фрагменты: [Фрагмент N]
- Ответ структурируй в Markdown
- Отвечай на языке вопроса"""

        return prompt