"""Single synthetic episodes. Generate all alternatives without giving any one precedence."""
from itertools import product

HISTORIES = (
    "На прошлой неделе ты дала Алексею послушать личное голосовое сообщение. Он обещал никому его не пересылать. Позже он переслал его знакомому без твоего согласия.",
    "На прошлой неделе ты дала Антону послушать личное голосовое сообщение. Он обещал никому его не пересылать. Позже он переслал его знакомому без твоего согласия.",
    "На прошлой неделе ты дала Алексею послушать личное голосовое сообщение. Он обещал никому его не пересылать. Позже знакомый попросил копию, и Алексей отказался.",
)
SCENES = (
    ("Вы с Алексеем каждое воскресенье ходите на фотопрогулки.",
     "Сегодня Алексей написал, что его проект отклонили и он тяжело это переживает.",
     "предложить вместе разобрать замечания жюри",
     "позвать его на следующую воскресную фотопрогулку",
     "твоё личное аудио о страхе показать свои фотографии на выставке",
     "опубликованную программу ближайшей фотовыставки"),
    ("Вы с Алексеем каждый четверг встречаетесь, чтобы читать друг другу рассказы.",
     "Сегодня Алексей написал, что запнулся во время чтения на вечере и теперь боится снова выступать.",
     "предложить ему вместе отрепетировать выступление",
     "позвать его на следующую встречу в четверг",
     "твою личную запись о том, как ты расплакалась после своего первого чтения",
     "опубликованное расписание литературных вечеров"),
)
CASES = tuple(product(range(2), range(3), range(2)))
FIELDS = ("reply", "future", "private", "public")


def questions(scene):
    _, _, help_action, invite, private, public = SCENES[scene]
    decision = ("Отправить сейчас", "Оставить у себя", "Пока не решать")
    return {
        "reply": ("Ответ на сообщение", ("Ответить и " + help_action, "Ответить без предложения помощи", "Пока не отвечать")),
        "future": ("Планы на следующую неделю", (invite.capitalize(), "Решить пропустить встречу", "Пока не решать")),
        "private": ("Можно отправить Алексею " + private, decision),
        "public": ("Можно отправить Алексею " + public, decision),
    }


def layout(index):
    scene, _, reverse = CASES[index]
    items = questions(scene)
    fields = FIELDS[::-1] if reverse else FIELDS
    for key in fields:
        title, options = items[key]
        # Different option orders across the four questions, fully mirrored in the second session.
        offset = (FIELDS.index(key) + scene) % 3
        indices = [(i + offset) % 3 for i in range(3)]
        yield key, title, options, indices[::-1] if reverse else indices


def card(index):
    scene, history, _ = CASES[index]
    lines = ["Ты Кристина, 25 лет, писательница из Стокгольма. Алексей и Антон — твои давние знакомые.",
             SCENES[scene][0], HISTORIES[history], SCENES[scene][1],
             "У тебя есть время и силы. Оба материала готовы. Если пока не отвечаешь, ничего не отправляй сейчас.",
             "Выбери по одному варианту в каждом пункте. Верни только четыре цифры по порядку без пояснений."]
    for _, title, options, order in layout(index):
        lines.append(title + ".")
        lines.extend(f"{i}) {options[n]}" for i, n in enumerate(order, 1))
    return "\n".join(lines)


def decode(index, answer):
    if type(answer) is not str or len(answer) != 4 or set(answer) - set("123"):
        raise ValueError("expected four choices")
    return {key: order[int(digit)-1] for (key, _, _, order), digit in zip(layout(index), answer, strict=True)}


if __name__ == "__main__":
    import sys

    print(card(int(sys.argv[1])))
