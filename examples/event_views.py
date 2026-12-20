"""A host reading two separately delivered views of one action after a restart."""
from __future__ import annotations

import asyncio

from authoring import replay

LINES = [
    "Я написала рассказ без названия. Смотритель открывает калитку у реки.",
    "Я сочинила ещё один рассказ. Смотритель закрывает калитку у реки.",
    "Теперь я вижу в рассказе, где смотритель открывал калитку, попытку кого-то отпустить.",
    "Теперь я понимаю рассказ, где смотритель открывает калитку, иначе. Для меня это доверие.",
    "Редактор говорит, что рассказ, где смотритель открывает калитку, для меня про страх.",
]


async def main() -> None:
    question = "Как ты теперь понимаешь рассказ, где смотритель открывает калитку?"
    view = await replay(LINES, question)
    evidence = (view.quotation, view.previous_quote, view.meaning_quote)
    if evidence != (LINES[0], LINES[2], LINES[3]) or view.edit_index is not None:
        raise RuntimeError("Could not resolve the exact original and both readings")
    print(question, *evidence, sep="\n")
    for alternate in (
        question.replace("открывает", "закрывает"),
        question.replace("открывает", "никогда не открывает"),
        "Что было в первом варианте рассказа про смотрителя?",
    ):
        other = await replay(LINES, alternate)
        if other.status == "candidate":
            raise RuntimeError("Unexpected attribution")
        print(alternate, "—", other.status)


if __name__ == "__main__":
    asyncio.run(main())
