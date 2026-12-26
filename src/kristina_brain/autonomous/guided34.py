"""Explicit operator enrollment of one additional view, never automatic recognition."""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable

from . import face34
from .calibrate341 import _append_checked, target
from .camera33 import Camera
from .people34 import SAMPLES, Vector, profiles


def guided(camera: Camera, db: sqlite3.Connection, name: str, say: Callable[[str], str], *,
           native: Vector, ask: Callable[[str], str]) -> None:
    key = target(db, name)
    stored_name = db.execute("SELECT name FROM people WHERE id=?", (key,)).fetchone()[0]
    known = profiles(db)
    if len(known[key]) >= SAMPLES * face34.MAX_VIEWS:
        raise ValueError("Нет свободного места для ракурса. Профиль не изменён.")
    others = [v for uid, group in known.items() if uid != key for v in group]

    def read() -> Vector | None:
        native.clear()
        sample = camera.sample()
        if sample.quality == "unavailable":
            raise RuntimeError("Нет сигнала камеры. Ничего не записано.")
        if sample.quality == "ambiguous":
            raise ValueError("Несколько лиц. Ничего не записано.")
        v = camera.vector if sample.quality == "single" else None
        if v is None:
            return None
        who, reason = face34.match(v, known, native=native or None)
        if (reason in ("conflict", "invalid") or who not in (None, key)
                or any(face34.similar(v, u) or (native and face34.similar(native, u)) for u in others)):
            raise ValueError("Неоднозначный образец или другой профиль. Ничего не записано.")
        return v.copy()

    say(f"Ручная привязка к профилю «{stored_name}». Имя подтверждаете вы. "
        "Один человек в кадре, смотрите прямо. Для отмены нажмите Ctrl+C.")
    group: list[Vector] = []
    last = start = time.monotonic()
    best = 0
    while time.monotonic() - start < 45:
        v = read()
        now = time.monotonic()
        if now - last > 1.2:
            group.clear()
        if v is not None and (not group or now - last >= .3):
            # Retain only a mutually consistent set in this short capture.
            group = [prior for prior in group if face34.similar(v, prior)]
            group.append(v)
            last = now
            if len(group) > best:
                best = len(group)
                say(f"Совместимые образцы · {best} из {SAMPLES}")
            if len(group) == SAMPLES:
                break
        time.sleep(.12)
    else:
        raise ValueError(f"Не собралась первая серия. Максимум {best} из {SAMPLES}. Ничего не записано.")

    try:
        answer = ask(f"Чтобы добавить эту серию к истории «{stored_name}», введите {stored_name} и нажмите Enter. "
                     "Пустая строка отменит запись.\n> ")
    except EOFError:
        answer = ""
    if answer.strip() != stored_name:
        raise ValueError("Имя не подтверждено. Ничего не записано.")

    # Test held-out frames against the new view alone as well as the complete
    # proposed gallery. Neither old matches nor typed names can pass this test.
    candidate = {**known, key: known[key] + group}
    say("Снова посмотрите прямо. Проверяю новые кадры перед сохранением.")
    start = time.monotonic()
    consecutive = checked = 0
    while time.monotonic() - start < 25:
        v = read()
        # Let queued frames from the terminal prompt pass before scoring.
        if time.monotonic() - start >= 1.5:
            if v is None:
                consecutive = 0
            else:
                checked += 1
                if (face34.identify(v, {key: group}) == key
                        and face34.match(v, candidate, native=native or None)[0] == key):
                    consecutive += 1
                    if consecutive == 3:
                        break
                else:
                    consecutive = 0
        time.sleep(.12)
    else:
        raise ValueError(f"Вторая серия не подтвердила первую. Проверено кадров {checked}. Ничего не записано.")

    _append_checked(db, key, known, [group])
    say("Новая серия анфас добавлена. Исходные образцы и история сохранены. Включаю наблюдение.")
