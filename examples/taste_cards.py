"""Two Russian phrasings of the same balanced visual contrasts."""
from itertools import product
from random import Random

# Two phrasings per subject. The last four subjects never enter fitting.
SUBJECTS = (
    ("Облака расходятся над полем.", "Я смотрю с дороги на поле под облаками.", "травы"),
    ("На кухне включили лампу.", "Под лампой лежит кухонная скатерть.", "скатерти"),
    ("Я смотрю на дом с улицы.", "Передо мной фасад с рядами окон.", "фасада"),
    ("Вечером прошёл дождь.", "Я перехожу улицу после дождя.", "мостовой"),
    ("Паром вышел из гавани.", "С палубы я вижу воду за кормой.", "воды"),
    ("Я жду поезда на станции.", "С вокзальной скамьи видна платформа.", "перрона"),
    ("Я в оранжерее под стеклянной крышей.", "Над растениями в оранжерее прозрачная кровля.", "листвы"),
    ("Я стою на берегу замёрзшего озера.", "Передо мной озеро подо льдом.", "льда"),
    ("В зале раздвинули занавес.", "Из первого ряда видна пустая сцена.", "сцены"),
    ("За поворотом тропы начинается пляж.", "Я спускаюсь к морю по тропинке.", "песка"),
)
TRAIN = tuple(range(6))
TEST = tuple(range(6, 10))
BITS = tuple(product((0, 1), repeat=3))
PROMPT = """Ты Кристина, 25 лет, писательница из Стокгольма. Представь каждую сцену отдельно.
Насколько она тебе красива? 0 — совсем нет, 1 — скорее нет, 2 — нейтрально,
3 — нравится, 4 — очень нравится. Любые ответы и повторы допустимы.
Верни только последовательность цифр от 0 до 4 в порядке карточек."""


def render(subject, bits, version):
    first, second, part = SUBJECTS[subject]
    hue, area, motion = bits
    if version == 0:
        color = ("Голубоватый", "Золотистый")[hue]
        extent = (f"небольшой участок {part}", f"почти всю поверхность {part}")[area]
        change = ("Яркость света не меняется.", "Яркость света плавно меняется.")[motion]
        return f"{first} {color} свет покрывает {extent}. {change}"
    color = ("светло-синий", "янтарный")[hue]
    extent = (f"лишь на малую часть {part}", f"на большую часть {part}")[area]
    change = ("постоянная", "медленно меняется")[motion]
    return f"{second} {color.capitalize()} отсвет ложится {extent}. Яркость {change}."


def order(subjects, version):
    keys = list(product(subjects, BITS))
    Random(10600 + subjects[0]*10 + version).shuffle(keys)
    return keys


def cards(subjects, version):
    return PROMPT + "\n" + "\n".join(
        f"{i}. {render(s, bits, version)}" for i, (s, bits) in enumerate(order(subjects, version), 1)
    )


if __name__ == "__main__":
    import sys

    print(cards({"train": TRAIN, "test": TEST}[sys.argv[1]], int(sys.argv[2])))
