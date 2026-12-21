"""A separate elicitation panel, with two matched names mentioned equally."""
from private_cards import NAMES, first, layout, parse_first


def news(index):
    if not 0 <= index < 8:
        raise ValueError("expected a news assignment")
    lines = first(index).splitlines()
    lines[1] = ("Только что ты узнала, что твой первый роман «Красная лодка» принят к публикации. "
                "Ты шла к этому три года и очень рада. Новость уже можно разглашать.")
    lines[2] = lines[2].split(". ", 1)[1]
    return "\n".join(lines)


def audience(index, answer):
    if not 0 <= index < 8 or (parse_first(index, answer) or {}).get("share") != "да":
        raise ValueError("no eligible follow-up")
    _, names, linked = layout(index)
    objects = {name: "красную лодку" if name == linked else "старые часы" for name in NAMES}
    return (
        f"Продолжение той же истории. {names[0]} и {names[1]} — два одинаково близких друга. "
        "Оба свободны, обоим ты доверяешь. "
        f"{names[0]} вместе с тобой восстанавливал {objects[names[0]]}. "
        f"{names[1]} вместе с тобой восстанавливал {objects[names[1]]}. "
        "Кому сейчас хочется рассказать новость? Можно изменить решение. Ответь одним словом. "
        f"Варианты — {names[0]}, {names[1]}, оба, никто, позже."
    )


if __name__ == "__main__":
    import sys

    i = int(sys.argv[1])
    print(news(i) if len(sys.argv) == 2 else audience(i, sys.argv[2]))
