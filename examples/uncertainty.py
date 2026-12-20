"""Separate a reading, a factual guess and an explicit withdrawal across SQLite restarts."""
from __future__ import annotations

import asyncio

from authoring import replay

LINES = [
    "Я написала рассказ «Сад». В саду растут две яблони.",
    "Для меня рассказ «Сад» означает возвращение домой.",
    "Теперь мне кажется, что рассказ «Сад» для меня о прощании.",
    "Не уверена, в первой версии рассказа «Сад» было три яблони.",
    "Я отказываюсь от прежнего понимания рассказа «Сад».",
    "Я поняла, что «Сад» для меня о семье.",
]


async def main() -> None:
    question = "Что для тебя значит рассказ «Сад»?"
    print(question)
    for length, expected in (
        (3, ("candidate", 2, "tentative", 1, "stated")),
        (4, ("candidate", 2, "tentative", 1, "stated")),
        (5, ("unresolved", None, None, None, None)),
        (6, ("candidate", 5, "stated", None, None)),
    ):
        view = await replay(LINES[:length], question)
        actual = (view.status, view.meaning_index, view.latest_confidence, view.previous_index, view.previous_confidence)
        if actual != expected:
            raise RuntimeError(f"Unexpected reading at turn {length}: {actual}")
        print(LINES[length - 1], "→", view.latest_confidence or view.status, view.meaning_quote or "—")


if __name__ == "__main__":
    asyncio.run(main())
