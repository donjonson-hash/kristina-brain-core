"""Stage 34 CLI. Camera access and biometric enrollment are explicit local operations."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

from . import face34
from .calibrate341 import calibrate, reset_views, target
from .camera33 import Box, Camera
from .live import is_active, owner
from .people34 import (
    SAMPLES,
    Vector,
    forget,
    label,
    profiles,
    register,
    session,
    storage,
)
from .vision_cli import OUTCOMES, QUALITY, RECEIPT, say, show

STAGE = "34.2"
REASONS = {
    "verify_empty": "второй детектор не нашёл лицо",
    "verify_multiple": "второй детектор нашёл несколько рамок",
    "verify_offset": "детекторы расходятся в положении лица",
    "eyes_missing": "не удалось найти оба глаза. Посмотрите прямо в камеру при свете спереди",
    "eyes_multiple": "несколько возможных положений глаз. Проверьте блики и тени",
    "eyes_conflict": "оценки положения глаз расходятся. На секунду удержите голову прямо",
    "native_only": "совпадение только по методу этапа 34", "both": "совпадение обоими методами",
    "eyes": "не подтверждено положение глаз", "blur": "размытие", "size": "мелкое лицо",
    "verification": "повторная проверка рамки", "light": "освещение", "border": "лицо у края",
    "texture": "недостаток деталей", "low": "низкое сходство", "near": "ниже порога",
    "conflict": "неоднозначное сходство", "invalid": "неверный формат", "empty": "нет профилей",
    "original": "исходные образцы", "additional": "дополнительные ракурсы",
}


def status(path: Path) -> None:
    if not path.is_file():
        say("Профилей ещё нет. Первый запуск — bash start34.sh --enroll Имя")
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        people = db.execute("SELECT id,name,json_array_length(vectors) AS samples FROM people ORDER BY key").fetchall()
        say(f"Индивидуальная память · профилей {len(people)}")
        for p in people:
            rows = db.execute("SELECT * FROM encounters WHERE person=? ORDER BY id DESC", (p["id"],)).fetchall()
            known = sum(r["outcome"] in ("visible", "not_detected") for r in rows)
            say(f"{p['name']} · встреч {len(rows)} · известных исходов {known} · образцов {p['samples']}")
            for r in rows[:5]:
                prior = json.loads(r["context"])["prior"]["effective"]
                say(f"  {r['started'][:19]} UTC · № {r['id']} · до встречи {prior:.1%} · "
                    f"{RECEIPT[r['receipt']]} · {OUTCOMES[r['outcome']]}")
    report = path.with_name("people-sensor.json")
    if report.is_file():
        info = json.loads(report.read_text())
        say(f"Последний запуск · {info['at'][:19]} UTC · {info['frames']} кадров · "
            f"совпадений {info['matched']} · без совпадения {info['unmatched']} · "
            f"без пригодного образца {info['unusable']}")

        if info.get("version") in ("34.1", "34.1.1", "34.1.2", "34.1.3", "34.1.4", STAGE):
            breakdown = " · ".join(f"{REASONS.get(k, k)} {n}" for k, n in info["reasons"].items())
            say(f"Этап {info['version']} · {breakdown}")
        if "continuity" in info:
            track = info["continuity"]
            say(f"Коротких пропусков {track.get('gaps', 0)} · восстановлений {track.get('recovered', 0)} · "
                f"разрывов {track.get('broken', 0)} · подтверждений благодаря восстановлению "
                f"{track.get('assisted_checks', 0)}")


def enroll(camera: Camera, db: sqlite3.Connection, name: str) -> None:
    say(f"Регистрация · {name}. Один человек, лицо прямо, оба глаза видны. Смотрите в камеру.")
    say("Сохраню только числовые признаки в локальной базе. Для отмены нажмите Ctrl+C.")
    started = time.monotonic()
    samples: list[Vector] = []
    last = started - 1
    while time.monotonic() - started < 60:
        sample = camera.sample()
        now = time.monotonic()
        vector = camera.vector
        if sample.quality == "unavailable":
            raise RuntimeError("Нет сигнала камеры. Профиль не записан.")
        if sample.quality != "single" or vector is None:
            if now - last > 1.2 or sample.quality == "ambiguous":
                samples.clear()
        elif now - last >= .35:
            if now - last > 1.2 or any(not face34.similar(vector, v) for v in samples):
                samples.clear()
            samples.append(vector)
            last = now
            say(f"Совместимые образцы · {len(samples)} из {SAMPLES}")
            if len(samples) == SAMPLES:
                register(db, name, samples)
                say(f"Профиль {name} создан. Регистрация не засчитана как встреча.")
                return
        time.sleep(.12)
    raise RuntimeError("За минуту не удалось собрать серию. Подойдите ближе, проверьте свет и фон.")


def report_counts(path: Path, counts: Counter[str], reasons: Counter[str],
                  continuity: Counter[str] | None = None) -> None:
    from datetime import UTC, datetime
    from tempfile import NamedTemporaryFile

    data = dict(at=datetime.now(UTC).isoformat(), frames=counts.total(), version=STAGE, reasons=dict(reasons),
                quality=dict(counts), continuity=dict(continuity or {}),
                matched=counts["matched"], unmatched=counts["unmatched"], unusable=counts["unusable"])
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out)
    os.replace(out.name, path.with_name("people-sensor.json"))


def watch(path: Path, camera: Camera, db: sqlite3.Connection, device: int, world: Path | None,
          diagnostics: dict[str, str], native: Vector) -> None:
    enrolled = profiles(db)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    last, announced = "", ""
    streak, failed, due, next_hint = 0, 0, 0., 0.
    with session(db, device, signal=say, world=world) as visitor:
        say(f"Этап {STAGE} · непрерывность зрительной встречи · остановка Ctrl+C")
        if visitor.blocked:
            say("Прерванная встреча. Оставьте кадр без лиц на 4 секунды.")
        while True:
            native.clear()
            diagnostics.clear()
            sample = camera.sample()
            frame_at = time.monotonic()
            vector = camera.vector if sample.quality == "single" else None
            who, reason = (face34.match(vector, enrolled, native=native or None) if vector is not None
                           else (None, diagnostics.get("reason", "invalid")))
            native.clear()
            q = sample.quality
            if q == "single":
                reasons[reason] += 1
                q = "matched" if who else ("unusable" if vector is None else "unmatched")
            counts[q] += 1
            track = visitor.continuity.stats
            before = track["assisted_checks"]
            events = visitor.feed(sample, frame_at, who, reason=reason, box=getattr(camera, "box", None))
            if frame_at >= due or events:
                report_counts(path, counts, reasons, track)
                due = frame_at + 5
            # Debounce console hints only. The encounter logic receives every frame.
            state = reason if q == "unusable" else (who if who else q)
            streak = streak + 1 if state == last else 1
            last = state
            if events:
                announced = state if q == "matched" else ""
            elif streak >= 3 and state != announced and frame_at >= next_hint:
                announced = state
                next_hint = frame_at + 2
                if q == "unusable":
                    say("Проверка лица · " + REASONS.get(reason, reason))
                elif q == "unmatched":
                    say("Оба глаза найдены. Нет уверенного совпадения с профилем.")
                elif q == "matched":
                    say("Оба глаза найдены. Есть совпадение с профилем.")
                else:
                    say("Датчик · " + QUALITY[q])
            for event in events:
                if event["event"] == "change":
                    say("Смена лица. Встреча прервана. Нужны 3 секунды без лица в кадре.")
                else:
                    if event["event"] == "arrival":
                        say(f"Профиль · {event['name']}")
                    show(event)
                    if event["event"] == "followup" and track["assisted_checks"] > before:
                        say("После короткого пропуска тот же профиль подтверждён заново.")
            failed = failed + 1 if q == "unavailable" else 0
            if failed >= 20:
                raise RuntimeError("Нет сигнала камеры. Проверьте устройство.")
            time.sleep(.15)


def main(root: Path) -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=f"Brain Core {STAGE} · индивидуальная память встреч")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--enroll", type=label, metavar="ИМЯ", help="создать локальный профиль и начать наблюдение")
    group.add_argument("--teach-front", type=label, metavar="ИМЯ", help="добавить серию анфас с ручным подтверждением имени")
    group.add_argument("--calibrate-front", type=label, metavar="ИМЯ", help="добавить подтверждённую серию анфас")
    group.add_argument("--calibrate", type=label, metavar="ИМЯ", help="добавить ракурсы существующему профилю")
    group.add_argument("--reset-views", type=label, metavar="ИМЯ", help="удалить только дополнительные ракурсы")
    group.add_argument("--forget", type=label, metavar="ИМЯ", help="удалить профиль вместе с его историей")
    group.add_argument("--status", action="store_true", help="показать историю без камеры")
    group.add_argument("--diagnose", action="store_true", help="проверить видеопоток и распознавание без записи встреч")
    group.add_argument("--study-continuity", action="store_true", help="проверить пропуски, смену лица и возврат без камеры")
    group.add_argument("--study", action="store_true", help="сравнить две истории без камеры и профилей пользователя")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--world", type=Path)
    args = parser.parse_args()
    path = root / "runtime" / "people.db"
    world = Path.home() / "work/Brainengine/Brain-Core-Autonomous-0.1/runtime/world.db"
    guard = path.with_name("vision.db")
    try:
        if args.study or args.study_continuity:
            from . import experiment34, experiment342
            for row in (experiment342.study() if args.study_continuity else experiment34.study()):
                print(json.dumps(row, ensure_ascii=False))
            return
        if args.status:
            status(path)
            return
        if is_active(path):
            raise ValueError("Сначала остановите этап 34 клавишами Ctrl+C.")
        if not (args.forget or args.reset_views) and is_active(guard):
            raise ValueError("Этап 33 использует камеру. Нажмите Ctrl+C в его терминале.")
        if args.diagnose:
            from .diagnose34 import diagnose
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with owner(path), owner(guard):
                diagnose(path, args.device, say)
            return
        with storage(path) as db:
            if args.reset_views:
                reset_views(db, args.reset_views)
                say("Оставлены исходные образцы и вся история встреч.")
                return
            if args.teach_front:
                if not sys.stdin.isatty():
                    raise ValueError("Ручная привязка доступна только в интерактивном терминале.")
                target(db, args.teach_front)
            calibration = args.calibrate_front or args.calibrate
            if calibration:
                target(db, calibration)
            if args.forget:
                forget(db, args.forget)
                say("Профиль и его встречи удалены из локальной базы.")
                return
            if args.enroll and db.execute("SELECT 1 FROM people WHERE key=?", (args.enroll.casefold(),)).fetchone():
                raise ValueError("Имя занято. Для наблюдения выполните bash start34.sh без параметров.")
            if not args.enroll and not profiles(db):
                raise ValueError("Сначала выполните bash start34.sh --enroll Имя")
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            diagnostics: dict[str, str] = {}
            native: Vector | None = None if args.enroll else []

            def describe(cv: Any, frame: Any, box: Box) -> Vector | None:
                return face34.extract(cv, frame, box, diagnostics=diagnostics, native=native)

            with owner(guard), Camera(args.device, describe=describe) as camera:
                if args.teach_front:
                    from .guided34 import guided
                    native = []
                    guided(camera, db, args.teach_front, say, native=native, ask=input)
                if calibration:
                    calibrate(camera, db, calibration, say, native=native, front=bool(args.calibrate_front))
                if args.enroll:
                    enroll(camera, db, args.enroll)
                native = []
                watch(path, camera, db, args.device, args.world or (world if world.is_file() else None),
                      diagnostics, native)
    except KeyboardInterrupt:
        say("Камера закрыта.")
    except (ValueError, RuntimeError, OSError, sqlite3.Error, ZoneInfoNotFoundError) as exc:
        parser.exit(1, f"Индивидуальная память · {exc}\n")
