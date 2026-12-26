"""Explicit additional views only. The original six samples are a permanent anchor."""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable

from . import face34
from .camera33 import Camera
from .people34 import SAMPLES, Vector, label, profiles


def target(db: sqlite3.Connection, name: str) -> str:
    row = db.execute("SELECT id FROM people WHERE key=?", (label(name).casefold(),)).fetchone()
    if not row:
        raise ValueError("Такого профиля нет. Для нового участника используйте --enroll.")
    return str(row[0])


def reset_views(db: sqlite3.Connection, name: str) -> None:
    key = target(db, name)
    anchor = profiles(db)[key][:SAMPLES]
    with db:
        db.execute("UPDATE people SET vectors=? WHERE id=?", (json.dumps(anchor), key))


def add_views(db: sqlite3.Connection, key: str, views: list[list[Vector]]) -> None:
    """Validate groups independently. Commit only when both old and new samples remain separable."""
    existing = profiles(db)
    initial = existing[key]
    if not views or len(initial) + len(views) * SAMPLES > SAMPLES * face34.MAX_VIEWS:
        raise ValueError("Нет свободного места для ракурса. Исходный профиль сохранён.")
    anchor = {person: group[:SAMPLES] if person == key else group for person, group in existing.items()}
    for view in views:
        if len(view) != SAMPLES or any(not face34.similar(v, u) for v in view for u in view):
            raise ValueError("Серия неоднородна. Профиль не изменён.")
        ids = [face34.identify(v, anchor) for v in view]
        if key not in ids or any(uid not in (None, key) for uid in ids):
            raise ValueError("Ракурс не подтверждён исходным профилем.")
        if any(face34.similar(v, u) for uid, others in existing.items() if uid != key for u in others for v in view):
            raise ValueError("Ракурс похож на другой профиль. Запись отменена.")
    candidates = {**existing, key: initial + [v for view in views for v in view]}
    if any(face34.identify(v, candidates) != uid for uid, samples in candidates.items() for v in samples):
        raise ValueError("Недостаточный отрыв от другого профиля. Изменений нет.")
    with db:
        db.execute("UPDATE people SET vectors=? WHERE id=?", (json.dumps(candidates[key], allow_nan=False), key))


def calibrate(camera: Camera, db: sqlite3.Connection, name: str, say: Callable[[str], str]) -> None:
    key = target(db, name)
    known = profiles(db)
    saved = len(known[key]) // SAMPLES
    if saved >= face34.MAX_VIEWS:
        raise ValueError("Три дополнительных ракурса уже записаны. Для наблюдения запустите без параметров.")
    anchors = {person: group[:SAMPLES] if person == key else group for person, group in known.items()}

    def capture() -> tuple[Vector | None, str | None]:
        sample = camera.sample()
        if sample.quality == "unavailable":
            raise RuntimeError("Камера недоступна. Изменений нет.")
        if sample.quality == "ambiguous":
            raise ValueError("Несколько лиц при калибровке. Изменений нет.")
        v = camera.vector if sample.quality == "single" else None
        who = face34.identify(v, anchors) if v is not None else None
        if who not in (None, key):
            raise ValueError("Обнаружен другой профиль. Изменений нет.")
        return v, who

    def confirm() -> None:
        say("Посмотрите прямо в камеру для подтверждения исходного профиля.")
        until = time.monotonic() + 30
        streak = 0
        while time.monotonic() < until:
            _, who = capture()
            streak = streak + 1 if who == key else 0
            if streak >= 3:
                return
            time.sleep(.12)
        raise ValueError("Исходный профиль не подтверждён. Сохранены прежние образцы.")

    say(f"Калибровка · {name}. Только один человек в кадре. Ctrl+C отменяет несохранённые изменения.")
    confirm()
    views = []
    prompts = ["Слегка поверните голову влево.", "Слегка поверните голову вправо.",
               "Сядьте чуть дальше, смотрите прямо."]
    for prompt in prompts[saved-1:]:
        say(prompt + " Оба глаза должны быть видны. Меняйте позу плавно.")
        until = time.monotonic() + 18
        group: list[Vector] = []
        last = time.monotonic()
        while time.monotonic() < until:
            v, who = capture()
            now = time.monotonic()
            if now - last > 1.2:
                group.clear()
            if v is not None and now - last >= .32:
                if any(not face34.similar(v, u) for u in group):
                    group.clear()
                if group or who == key:
                    group.append(v)
                    last = now
                if len(group) == SAMPLES:
                    views.append(group)
                    say(f"Собран ракурс {saved + len(views) - 1} из 3.")
                    break
            time.sleep(.12)
        else:
            say("Не удалось подтвердить этот ракурс. Останавливаю сбор.")
            break
    if not views:
        raise ValueError("Подходящих серий нет. Исходный профиль не изменён.")
    confirm()
    add_views(db, key, views)
    say(f"Добавлено ракурсов · {len(views)}. История встреч сохранена. Начинаю наблюдение.")
