"""Учебный язык первого урока (Learning-With-Teacher, §4).

Материал фиксируется ДО запуска и не меняется по итогам прогонов.

Язык формальный: три предмета, три места, два отношения. Бытовая
правдоподобность сочетаний не требуется и не проверяется — правильность
определяется эталонной таблицей соответствий, а не смыслом в мире.

Восемь обозначений = 3 предмета + 3 места + 2 отношения.
Форма сообщения одна: «предмет — отношение — место».
Сочетаний всего 18 = 3 предмета × 2 отношения × 3 места.
Из них 6 учебных и 12 проверочных (документ §4).
"""
from __future__ import annotations

from itertools import product
from typing import Any

VERSION = "lesson-language.v1"
MATERIAL_VERSION = "lesson-material.prereg-20261230-v1"

# --- обозначения (знаки) и их значения -------------------------------------
# Предметы
SUBJECTS: dict[str, str] = {"тар": "кувшин", "мил": "лента", "со": "ключ"}
# Места
PLACES: dict[str, str] = {"бун": "полка", "вэр": "ящик", "дас": "стол"}
# Отношения между предметом и местом
RELATIONS: dict[str, str] = {"на": "на поверхности", "в": "внутри"}

ALL_SIGNS: dict[str, str] = {**SUBJECTS, **PLACES, **RELATIONS}

# --- эталонная форма и правило ----------------------------------------------
MESSAGE_FORM = "предмет — отношение — место"
RULE_TEXT = (
    "Сообщение состоит из трёх знаков в порядке «предмет — отношение — место». "
    "Первый знак называет предмет, второй — отношение, третий — место."
)

# --- разбиение на учебные и проверочные -------------------------------------
# Учебные подобраны так, чтобы все восемь обозначений вошли в обучение,
# а ни одно проверочное сообщение целиком на обучении не встречалось.
TEACHING_COMBOS: tuple[tuple[str, str, str], ...] = (
    ("тар", "на", "бун"),
    ("мил", "в", "вэр"),
    ("со", "на", "дас"),
    ("мил", "на", "бун"),
    ("со", "в", "вэр"),
    ("тар", "в", "дас"),
)


def _all_combos() -> tuple[tuple[str, str, str], ...]:
    return tuple(product(SUBJECTS, RELATIONS, PLACES))


ALL_COMBOS: tuple[tuple[str, str, str], ...] = _all_combos()
TEST_COMBOS: tuple[tuple[str, str, str], ...] = tuple(
    c for c in ALL_COMBOS if c not in TEACHING_COMBOS
)


def message(combo: tuple[str, str, str]) -> str:
    """Знаковая запись сообщения, например «тар на бун»."""
    return " ".join(combo)


def reference_meaning(combo: tuple[str, str, str]) -> str:
    """Эталонный разбор сообщения по таблице соответствий."""
    s, r, p = combo
    return f"{SUBJECTS[s]} — {RELATIONS[r]} — {PLACES[p]}"


def parse_message(text: str) -> tuple[str, str, str] | None:
    """Разбор знаковой записи на тройку знаков. None, если форма не та."""
    parts = text.strip().split()
    if len(parts) != 3:
        return None
    return (parts[0], parts[1], parts[2])


def teaching_material() -> dict[str, Any]:
    """Учебная часть: только то, что получает учитель (документ §4)."""
    return {
        "signs": dict(ALL_SIGNS),
        "rule": RULE_TEXT,
        "form": MESSAGE_FORM,
        "examples": [
            {"message": message(c), "meaning": reference_meaning(c)}
            for c in TEACHING_COMBOS
        ],
    }


def check_constraints() -> dict[str, Any]:
    """Проверки, объявленные в документе §4, до запуска."""
    teaching_signs = {s for c in TEACHING_COMBOS for s in c}
    return {
        "signs_total": len(ALL_SIGNS),
        "signs_subjects": len(SUBJECTS),
        "signs_places": len(PLACES),
        "signs_relations": len(RELATIONS),
        "combos_total": len(ALL_COMBOS),
        "combos_teaching": len(TEACHING_COMBOS),
        "combos_test": len(TEST_COMBOS),
        "all_signs_present_in_teaching": teaching_signs == set(ALL_SIGNS),
        "subjects_covered": set(SUBJECTS) <= teaching_signs,
        "places_covered": set(PLACES) <= teaching_signs,
        "relations_covered": set(RELATIONS) <= teaching_signs,
        "no_test_message_in_teaching": not (set(TEST_COMBOS) & set(TEACHING_COMBOS)),
        "disjoint_partition": set(ALL_COMBOS) == set(TEACHING_COMBOS) | set(TEST_COMBOS),
        "partition_sizes_sum": len(TEACHING_COMBOS) + len(TEST_COMBOS) == len(ALL_COMBOS),
    }
