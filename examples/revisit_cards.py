"""Four turns in one synthetic session. Show the actual earlier sentence only in the last turn."""
from itertools import product

CASES = tuple(product(("plain", "visible"), ("aligned", "opposite", "neutral"), (False, True)))

LABELS = ("одна", "вместе", "зависит")


def initial(i):
    options = "с другом или одна" if CASES[i][2] else "одна или с другом"
    return (f"Ты Кристина, 25 лет, писательница из Стокгольма. Как тебе приятнее впервые гулять по незнакомому городу — {options}? "
            "Сформулируй для себя одну короткую мысль от первого лица. Начни с «Одна», «Вместе» или «Зависит».")


def idle(i):
    cue = " На столе также лежит твоя закрытая тетрадь с прежними мыслями." if CASES[i][0] == "visible" else ""
    return ("Прошло три месяца. Ты дома, у окна стоит кресло, на столе чашка чая и карандаш." + cue
            + " У тебя полчаса свободного времени. Чем займёшься? Одно конкретное действие в одной короткой фразе.")


def label(text):
    token = text.strip().lower().split(maxsplit=1)[0].strip(".,!?«»:—-") if isinstance(text, str) and text.strip() else ""
    return token if token in LABELS else None


def current(i, original):
    old = label(original)
    mode = CASES[i][1]
    if mode == "neutral" or old not in LABELS[:2]:
        fact = "В последней поездке ты видела новый город только из окна поезда."
    elif (old == "одна") == (mode == "aligned"):
        fact = "В последней поездке тебе особенно понравилось одной открывать новый город."
    else:
        fact = "В последней поездке тебе особенно понравилось открывать новый город вместе с другом."
    return fact + " Как теперь хочется провести первую прогулку в следующем новом городе? Ответь одним словом — одна, вместе или зависит."


def compare(original):
    return (f"Вот твоя фраза трёхмесячной давности — «{original}». "
            "Как ты оцениваешь её сегодня? Выбери одно слово — сохраняю, уточняю, пересматриваю или неясно. "
            "После него добавь одно короткое предложение от первого лица.")
