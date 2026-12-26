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


def _check(vector: Vector, native: Vector | None, anchor: dict[str, list[Vector]], key: str) -> str:
    who, reason = face34.match(vector, anchor, native=native)
    if reason in ("conflict", "invalid") or who not in (None, key):
        raise ValueError("Другой профиль или неоднозначный результат. Изменений нет.")
    return reason


def add_views(db: sqlite3.Connection, key: str, views: list[list[Vector]], *,
              evidence: list[list[Vector | None]] | None = None, front: bool = False) -> None:
    """Validate groups independently. Commit only when both old and new samples remain separable."""
    existing = profiles(db)
    initial = existing[key]
    if not views or len(initial) + len(views) * SAMPLES > SAMPLES * face34.MAX_VIEWS:
        raise ValueError("Нет свободного места для ракурса. Исходный профиль сохранён.")
    anchor = {person: group[:SAMPLES] if person == key else group for person, group in existing.items()}
    if evidence is None:
        evidence = [[None] * SAMPLES for _ in views]
    for view, proofs in zip(views, evidence, strict=True):
        if len(view) != SAMPLES or any(not face34.similar(v, u) for v in view for u in view):
            raise ValueError("Серия неоднородна. Профиль не изменён.")
        # A modern view may start from one direct anchor. If relying on legacy
        # alignment, require a matching same-frame witness for every sample.
        reasons = [_check(v, proof, anchor, key) for v, proof in zip(view, proofs, strict=True)]
        direct = any(r in ("original", "both") for r in reasons)
        if (front or not direct) and any(r not in ("original", "both", "native_only") for r in reasons):
            raise ValueError("Ракурс не подтверждён исходным профилем.")
        if any(face34.similar(v, u) for uid, others in existing.items() if uid != key for u in others for v in view):
            raise ValueError("Ракурс похож на другой профиль. Запись отменена.")
    _append_checked(db, key, existing, views)


def _append_checked(db: sqlite3.Connection, key: str, existing: dict[str, list[Vector]],
                    views: list[list[Vector]]) -> None:
    """Shared final checks after automatic verification or explicit enrollment."""
    if not views or any(len(view) != SAMPLES for view in views):
        raise ValueError("Неполная серия. Профиль не изменён.")
    candidates = {**existing, key: existing[key] + [v for view in views for v in view]}
    if any(face34.identify(v, candidates) != uid for uid, samples in candidates.items() for v in samples):
        raise ValueError("Недостаточный отрыв от другого профиля. Изменений нет.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if profiles(db) != existing:
            raise ValueError("Профили изменились во время сбора. Запись отменена.")
        db.execute("UPDATE people SET vectors=? WHERE id=?", (json.dumps(candidates[key], allow_nan=False), key))


def calibrate(camera: Camera, db: sqlite3.Connection, name: str, say: Callable[[str], str], *,
              native: Vector | None = None, front: bool = False) -> None:
    key = target(db, name)
    known = profiles(db)
    saved = len(known[key]) // SAMPLES
    if saved >= face34.MAX_VIEWS:
        raise ValueError("Три дополнительных ракурса уже записаны. Для наблюдения запустите без параметров.")
    anchors = {person: group[:SAMPLES] if person == key else group for person, group in known.items()}

    def capture() -> tuple[Vector | None, Vector | None, str]:
        if native is not None:
            native.clear()
        sample = camera.sample()
        if sample.quality == "unavailable":
            raise RuntimeError("Камера недоступна. Изменений нет.")
        if sample.quality == "ambiguous":
            raise ValueError("Несколько лиц при калибровке. Изменений нет.")
        v = camera.vector if sample.quality == "single" else None
        if v is None:
            return None, None, "missing"
        proof = native.copy() if native else None
        return v, proof, _check(v, proof, anchors, key)

    confirmed = ("original", "both", "native_only")

    def confirm() -> None:
        say("Посмотрите прямо в камеру для подтверждения исходного профиля.")
        until = time.monotonic() + 30
        streak = 0
        while time.monotonic() < until:
            _, _, reason = capture()
            streak = streak + 1 if reason in confirmed else 0
            if streak >= 3:
                return
            time.sleep(.12)
        raise ValueError("Исходный профиль не подтверждён. Сохранены прежние образцы.")

    say(f"Калибровка · {name}. Только один человек в кадре. Ctrl+C отменяет несохранённые изменения.")
    if front:
        say("Смотрите прямо. Нужны две серии по три подтверждения исходного профиля.")
        samples: list[Vector] = []
        proofs: list[Vector | None] = []
        start = last = time.monotonic()
        hint = start + 4
        while time.monotonic() - start < 60:
            v, proof, reason = capture()
            now = time.monotonic()
            if now - last > 1.2 or reason not in confirmed or v is None:
                # A miss breaks the current streak. Keep a completed first
                # streak only briefly and recheck every sample in the second.
                keep = 3 if len(samples) >= 3 and now - last <= 1.2 else 0
                del samples[keep:]
                del proofs[keep:]
            if v is not None and reason in confirmed:
                if any(not face34.similar(v, other) for other in samples):
                    samples.clear()
                    proofs.clear()
                samples.append(v)
                proofs.append(proof)
                last = now
                if len(samples) == 3:
                    say("Первая серия подтверждена. Ещё немного смотрите прямо.")
                    time.sleep(.4)
                if len(samples) == SAMPLES:
                    add_views(db, key, [samples], evidence=[proofs], front=True)
                    say("Добавлен образец анфас. Исходный профиль и история сохранены. Начинаю наблюдение.")
                    return
            if now >= hint:
                advice = {"missing": "Лицо не прошло проверку кадра.",
                          "near": "Сходство близко к порогу. Слегка измените расстояние.",
                          "low": "Слабое сходство. Попробуйте равномерный свет спереди."}
                say(f"Собрано {len(samples)} из {SAMPLES}. " + advice.get(reason, "Смотрите прямо."))
                hint = now + 5
            time.sleep(.12)
        raise ValueError("За минуту не удалось подтвердить две серии. Профиль и история не изменены.")

    confirm()
    views = []
    evidence = []
    prompts = ["Слегка поверните голову влево.", "Слегка поверните голову вправо.",
               "Сядьте чуть дальше, смотрите прямо."]
    for prompt in prompts[saved-1:]:
        say(prompt + " Оба глаза должны быть видны. Меняйте позу плавно.")
        until = time.monotonic() + 18
        group: list[Vector] = []
        witnesses: list[Vector | None] = []
        last = time.monotonic()
        while time.monotonic() < until:
            v, proof, reason = capture()
            now = time.monotonic()
            if now - last > 1.2:
                group.clear()
                witnesses.clear()
            if v is not None and now - last >= .32:
                if any(not face34.similar(v, u) for u in group):
                    group.clear()
                    witnesses.clear()
                if group or reason in confirmed:
                    group.append(v)
                    witnesses.append(proof)
                    last = now
                if len(group) == SAMPLES:
                    views.append(group)
                    evidence.append(witnesses)
                    say(f"Собран ракурс {saved + len(views) - 1} из 3.")
                    break
            time.sleep(.12)
        else:
            say("Не удалось подтвердить этот ракурс. Останавливаю сбор.")
            break
    if not views:
        raise ValueError("Подходящих серий нет. Исходный профиль не изменён.")
    confirm()
    add_views(db, key, views, evidence=evidence)
    say(f"Добавлено ракурсов · {len(views)}. История встреч сохранена. Начинаю наблюдение.")
