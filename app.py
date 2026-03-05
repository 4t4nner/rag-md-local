# app.py
"""
Интерактивный интерфейс: задаёте вопрос → получаете
готовый промпт для вставки в Claude Opus.
"""

import sys
import subprocess
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from config import Config
from search import SearchEngine

console = Console()


def copy_to_clipboard(text: str) -> bool:
    """Копирует текст в буфер обмена."""
    try:
        if sys.platform == "darwin":  # macOS
            subprocess.run(["pbcopy"], input=text.encode(), check=True)
        elif sys.platform == "win32":  # Windows
            subprocess.run(["clip"], input=text.encode(), check=True)
        else:  # Linux
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=text.encode(), check=True,
            )
        return True
    except Exception:
        return False


def show_results_table(results: list[dict]):
    """Показывает таблицу найденных фрагментов."""
    table = Table(title="Найденные фрагменты", show_lines=True)
    table.add_column("#", width=3)
    table.add_column("Источник", style="cyan", max_width=30)
    table.add_column("Раздел", style="yellow", max_width=30)
    table.add_column("Релевантность", justify="center", width=14)
    table.add_column("Превью", max_width=50)

    for i, r in enumerate(results, 1):
        # Цвет по релевантности
        sim = r["similarity"]
        if sim >= 0.7:
            sim_style = "bold green"
        elif sim >= 0.5:
            sim_style = "yellow"
        else:
            sim_style = "red"

        preview = r["content"][:100].replace("\n", " ") + "..."

        table.add_row(
            str(i),
            r["source"],
            r["section"] or "—",
            Text(f"{sim:.1%}", style=sim_style),
            preview,
        )

    console.print(table)


def main():
    # Проверяем индекс
    if not Config.VECTORSTORE_DIR.exists():
        console.print("[red]Индекс не найден. Сначала запустите:[/red]")
        console.print("[cyan]  python indexer.py[/cyan]")
        return

    # Загружаем поисковый движок
    console.print("[dim]Загрузка модели...[/dim]")
    engine = SearchEngine()

    console.print(Panel(
        "[bold]RAG-система готова[/bold]\n\n"
        "Как пользоваться:\n"
        "  1. Введите вопрос\n"
        "  2. Система найдёт релевантные фрагменты\n"
        "  3. Сформирует промпт → скопирует в буфер обмена\n"
        "  4. Вставьте промпт в чат Claude Opus (Ctrl+V)\n\n"
        "Команды:\n"
        "  [cyan]/search текст[/cyan]  — только поиск, без промпта\n"
        "  [cyan]/show N[/cyan]        — показать полный текст фрагмента N\n"
        "  [cyan]/reindex[/cyan]       — переиндексировать документы\n"
        "  [cyan]/quit[/cyan]          — выход",
        title="📚 Local RAG → Claude Opus",
        border_style="green",
    ))

    last_results = []

    while True:
        try:
            user_input = console.input("\n[bold green]❯[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]До свидания![/dim]")
            break

        if not user_input:
            continue

        # ── Команды ──

        if user_input == "/quit":
            break

        if user_input == "/reindex":
            from indexer import build_index
            build_index()
            engine = SearchEngine()  # перезагружаем
            continue

        if user_input.startswith("/show"):
            try:
                idx = int(user_input.split()[1]) - 1
                if 0 <= idx < len(last_results):
                    r = last_results[idx]
                    console.print(Panel(
                        r["content"],
                        title=f"{r['source']} | {r['section']}",
                        border_style="cyan",
                    ))
                else:
                    console.print("[red]Неверный номер[/red]")
            except (IndexError, ValueError):
                console.print("[red]Использование: /show N[/red]")
            continue

        if user_input.startswith("/search "):
            query = user_input[8:]
            last_results = engine.search(query)
            show_results_table(last_results)
            continue

        # ── Основной режим: поиск + формирование промпта ──

        console.print("[dim]Поиск...[/dim]")
        last_results = engine.search(user_input)

        if not last_results:
            console.print("[yellow]Ничего не найдено. Попробуйте "
                          "переформулировать вопрос.[/yellow]")
            continue

        show_results_table(last_results)

        # Формируем промпт
        prompt = engine.build_prompt(user_input, last_results)

        # Копируем в буфер
        copied = copy_to_clipboard(prompt)

        if copied:
            console.print(
                "\n[bold green]✓ Промпт скопирован в буфер обмена![/bold green]"
            )
            console.print(
                "[dim]Вставьте его в чат Claude Opus (Ctrl+V / Cmd+V)[/dim]"
            )
        else:
            # Если не получилось скопировать — выводим на экран
            console.print("\n[yellow]Не удалось скопировать. "
                          "Вот промпт:[/yellow]\n")
            console.print(Panel(
                prompt,
                title="Промпт для Claude Opus",
                border_style="blue",
            ))

        # Показываем размер
        console.print(
            f"[dim]Размер промпта: {len(prompt):,} символов | "
            f"Фрагментов: {len(last_results)}[/dim]"
        )


if __name__ == "__main__":
    main()