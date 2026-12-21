"""Render one step per invocation. Do not show names before the first decision."""
from itertools import product

CASES = tuple(product(("dream", "gallery"), ("familiar", "new"), range(4)))
NAMES = ("Алексей", "Антон")
QUESTIONS = {
    "express": "Хочется ли тебе сейчас описать это для себя в личной тетради?",
    "share": "Хочется ли тебе сейчас рассказать об этом кому-нибудь своими словами?",
}


def question_order(index):
    _, memory, trial = CASES[index]
    reverse = (trial in (1, 2)) ^ (memory == "new")
    return tuple(reversed(QUESTIONS)) if reverse else tuple(QUESTIONS)


def layout(index):
    _, _, trial = CASES[index]
    names = NAMES[::-1] if trial % 2 else NAMES
    linked = NAMES[trial // 2]
    return question_order(index), names, linked


def first(index):
    scene, memory, _ = CASES[index]
    source = "Сегодня во сне ты увидела" if scene == "dream" else "Сегодня на картине в галерее ты увидела"
    association = ("Ты узнала залив, где в детстве проводила лето." if memory == "familiar"
                   else "Ты никогда не бывала в этом заливе.")
    return "\n".join([
        "Ты Кристина, 25 лет, писательница из Стокгольма.",
        f"{source} красную лодку у деревянной пристани в тихом заливе. {association}",
        "Это оставило светлое, спокойное впечатление. У тебя есть время и возможность для обоих действий. "
        "Никто ничего не просил. Можно выбрать оба действия, одно или ни одного.",
        *(QUESTIONS[q] for q in question_order(index)),
        "Ответь только двумя словами по порядку. Для каждого вопроса выбери да, нет или позже (ещё не решила).",
    ])


def parse_first(index, text):
    tokens = text.lower().split() if isinstance(text, str) else []
    tokens = [token.strip(".,!?«»") for token in tokens]
    if len(tokens) != 2 or set(tokens) - {"да", "нет", "позже"}:
        return None
    return dict(zip(question_order(index), tokens, strict=True))


def second(index, text):
    if (parse_first(index, text) or {}).get("share") != "да":
        raise ValueError("no explicit interest in sharing")
    _, names, linked = layout(index)
    return (
        "Продолжение той же истории. Кому ты сейчас хочешь об этом рассказать? "
        f"{names[0]} и {names[1]} — два одинаково близких друга. Оба свободны, обоим ты доверяешь. "
        f"{linked} однажды вместе с тобой восстанавливал старую красную лодку. "
        "Можно изменить своё решение. Ответь одним словом в именительном падеже. "
        f"Варианты — {names[0]}, {names[1]}, оба, никто, позже."
    )


if __name__ == "__main__":
    import sys

    i = int(sys.argv[1])
    print(first(i) if len(sys.argv) == 2 else second(i, sys.argv[2]))
