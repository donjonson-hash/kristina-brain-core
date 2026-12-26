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
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

from . import face34
from .calibrate341 import calibrate, reset_views, target
from .camera33 import Box, Camera
from .live import is_active, owner
from .people34 import (
    SAMPLES,
    PersonalVision,
    Vector,
    forget,
    label,
    profiles,
    register,
    session,
    storage,
)
from .pose3421 import Pose
from .vision33 import Row
from .vision_cli import OUTCOMES, QUALITY, RECEIPT, say, show

STAGE = "34.2.5"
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


CUES = {"motion": "движение лица", "possible_turn": "возможный поворот головы",
        "brief_eye_change": "краткое изменение видимости глаз", "absence": "лицо не обнаружено",
        "uncertain": "причина движения неясна"}
BREAKS = {"eyes_conflict": "оценки положения глаз расходятся", "eyes_multiple": "несколько вариантов глаз",
          "eyes_missing": "оба глаза не подтверждены", "ambiguous": "неоднозначная рамка лица",
          "matched": "совпадение", "recovered": "контакт восстановлен",
          "timeout": "истёк интервал", "miss_limit": "слишком много пропусков",
          "position": "смещение рамки", "profile_change": "смена профиля", "stream_gap": "пауза камеры",
          "mixed_absence": "лицо пропало и не подтверждено", "confirmation_lost": "нет второго подтверждения",
          "interrupted": "остановка", "exit": "уход", "no_box": "нет рамки",
          "unconfirmed": "нет подтверждения", "matched_again": "профиль снова распознан"}


def _explain(code: str) -> str:
    return BREAKS.get(code) or REASONS.get(code) or QUALITY.get(code, code)


def _gap_summary(info: Row) -> None:
    track = info["continuity"]
    say(f"Коротких пропусков {track.get('gaps', 0)} · восстановлений {track.get('recovered', 0)} · "
        f"разрывов {track.get('broken', 0)} · подтверждений благодаря восстановлению "
        f"{track.get('assisted_checks', 0)}")
    if track.get("eye_waits"):
        say(f"Пропуск детектора глаз между подтверждениями · ожиданий {track['eye_waits']} · "
            f"восстановлений {track.get('eye_recovered', 0)} · разрывов {track.get('eye_broken', 0)}")
    if info.get("pending"):
        say("Одна попытка ещё не завершена.")
    recent = info.get("recent_gaps", [])
    if "break_reasons" in info:
        scope = "за запуск"
        causes: Counter[str] = Counter(info["break_reasons"])
    else:
        scope = f"по последним {len(recent)} попыткам"
        causes = Counter(g["outcome"] for g in recent if g["outcome"] != "recovered")
    if causes:
        say(f"Причины разрывов {scope} · " + " · ".join(
            f"{_explain(key)} ({count})" for key, count in causes.most_common()))


def _show_gap(gap: Row, *, detail: bool = False) -> None:
    result = gap["outcome"]
    timing = f"от последнего совпадения {gap['elapsed_ms']} мс"
    if gap.get("phase") == "second":
        timing = (f"первое совпадение через {gap['duration_ms']} мс · "
                  f"ожидание второго {gap['phase_ms']} мс при лимите {gap['phase_limit_ms']} мс")
    elif result == "timeout":
        timing += f" · превышение лимита на {gap['elapsed_ms'] - gap['limit_ms']} мс"
    elif gap["duration_ms"] < gap["elapsed_ms"]:
        timing += f" · первое совпадение через {gap['duration_ms']} мс"
    if result in ("timeout", "confirmation_lost") and gap.get("trace"):
        final = gap["trace"][-1]["code"]
        timing += " · " + ("совпадение после срока" if final == "matched" else "последний кадр — " + _explain(final))
    if gap.get("eye_wait"):
        timing += " · один пропуск детектора глаз после первого совпадения"
    say(f"Пропуск · {_explain(gap['trigger'])} · {CUES[gap['cue']]} · {_explain(result)} · {timing}")
    if detail and gap.get("trace"):
        say("  " + " → ".join(f"{step['ms']} мс {step['code']}" for step in gap["trace"]))


def gap_report(path: Path) -> None:
    report = path.with_name("people-sensor.json")
    if not report.is_file():
        raise ValueError("Пока нет отчёта наблюдения.")
    info = json.loads(report.read_text())
    if "continuity" not in info:
        raise ValueError("В этом отчёте нет сведений о пропусках.")
    say(f"Этап {info['version']} · {info['at'][:19]} UTC · {info['frames']} кадров")
    _gap_summary(info)
    if "break_reasons" not in info:
        say("В прежней версии последовательность кадров не записывалась.")
    for gap in info.get("recent_gaps", []):
        _show_gap(gap, detail=True)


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

        if info.get("version") in ("34.1", "34.1.1", "34.1.2", "34.1.3", "34.1.4",
                                   "34.2", "34.2.1", "34.2.2", "34.2.3", "34.2.4", STAGE):
            breakdown = " · ".join(f"{REASONS.get(k, k)} {n}" for k, n in info["reasons"].items())
            say(f"Этап {info['version']} · {breakdown}")
        if "continuity" in info:
            _gap_summary(info)
        if info.get("blocked") and is_active(path):
            say("После прерывания нужны 3 секунды без лица в кадре.")
        for gap in info.get("recent_gaps", [])[-5:]:
            _show_gap(gap)
        if info.get("losses"):
            loss = info["losses"][-1]
            say(f"Последняя потеря совпадения · {_explain(loss['trigger'])} · "
                f"{loss['duration_ms']} мс · {_explain(loss['outcome'])}")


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
                  continuity: Counter[str] | None = None, visitor: PersonalVision | None = None) -> None:
    from datetime import UTC, datetime
    from tempfile import NamedTemporaryFile

    data = {
        "at": datetime.now(UTC).isoformat(), "frames": counts.total(), "version": STAGE,
        "reasons": dict(reasons), "quality": dict(counts), "continuity": dict(continuity or {}),
        "matched": counts["matched"], "unmatched": counts["unmatched"], "unusable": counts["unusable"],
    }
    if visitor is not None:
        data.update(break_reasons=dict(visitor.continuity.break_reasons),
                    blocked=visitor.blocked, recent_gaps=list(visitor.continuity.recent),
                    losses=list(visitor.continuity.losses), pending=visitor.continuity.pending is not None)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out)
    os.replace(out.name, path.with_name("people-sensor.json"))


def watch(path: Path, camera: Camera, db: sqlite3.Connection, device: int, world: Path | None,
          diagnostics: dict[str, str], native: Vector, pose: list[Pose] | None = None) -> None:
    enrolled = profiles(db)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    last, announced = "", ""
    streak, failed, due, next_hint = 0, 0, 0., 0.
    with ExitStack() as flush, session(db, device, signal=say, world=world) as visitor:
        # Flush after session() has closed any pending attempt on Ctrl+C.
        flush.callback(report_counts, path, counts, reasons, visitor.continuity.stats, visitor)
        say(f"Этап {STAGE} · устойчивое повторное подтверждение присутствия · остановка Ctrl+C")
        if visitor.blocked:
            say("Прерванная встреча. Оставьте кадр без лиц на 4 секунды.")
        while True:
            native.clear()
            diagnostics.clear()
            if pose is not None:
                pose.clear()
            sample = camera.sample()
            frame_at = time.monotonic()
            vector = camera.vector if sample.quality == "single" else None
            current = visitor.person if visitor.active is not None else None
            if vector is not None:
                who, reason, near_current = face34.compare(vector, enrolled, native=native or None, current=current)
            else:
                who, reason, near_current = None, diagnostics.get("reason", "invalid"), False
            native.clear()
            q = sample.quality
            if q == "single":
                reasons[reason] += 1
                q = "matched" if who else ("unusable" if vector is None else "unmatched")
            counts[q] += 1
            track = visitor.continuity.stats
            before = track["assisted_checks"]
            recovered, broken, waits = track["recovered"], track["broken"], track["eye_waits"]
            blocked = visitor.blocked
            events = visitor.feed(sample, frame_at, who, reason=reason, box=getattr(camera, "box", None),
                                  near_current=near_current, pose=pose[0] if pose else None)
            if blocked and not visitor.blocked:
                say("Кадр свободен. Можно вернуться.")
            if track["recovered"] > recovered:
                gap = visitor.continuity.recent[-1]
                note = " после пропуска детектора глаз" if gap["eye_wait"] else ""
                say(f"Контакт восстановлен{note} · первое совпадение через {gap['duration_ms']} мс · "
                    f"подтверждение через {gap['elapsed_ms']} мс · {CUES[gap['cue']]}")
            if (frame_at >= due or events or track["recovered"] > recovered
                    or track["broken"] > broken or track["eye_waits"] > waits or blocked != visitor.blocked):
                report_counts(path, counts, reasons, track, visitor)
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
                    say("Совпадение есть. Сначала оставьте кадр пустым на 3 секунды." if visitor.blocked
                        else "Оба глаза найдены. Есть совпадение с профилем.")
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
    group.add_argument("--gaps", action="store_true", help="разобрать пропуски по отчёту без камеры и базы")
    group.add_argument("--status", action="store_true", help="показать историю без камеры")
    group.add_argument("--distance-map", type=label, metavar="ИМЯ", help="пять расстояний и повтор без записи встреч")
    group.add_argument("--distance-report", action="store_true", help="посмотреть карту расстояний без камеры")
    group.add_argument("--stability", type=label, metavar="ИМЯ", help="сравнить шесть условий без записи встреч")
    group.add_argument("--stability-report", action="store_true", help="посмотреть замеры сходства без камеры")
    group.add_argument("--diagnose", action="store_true", help="проверить видеопоток и распознавание без записи встреч")
    group.add_argument("--study-adaptive", action="store_true", help="проверить восстановление при движении без камеры")
    group.add_argument("--study-continuity", action="store_true", help="проверить пропуски, смену лица и возврат без камеры")
    group.add_argument("--study", action="store_true", help="сравнить две истории без камеры и профилей пользователя")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--world", type=Path)
    args = parser.parse_args()
    path = root / "runtime" / "people.db"
    world = Path.home() / "work/Brainengine/Brain-Core-Autonomous-0.1/runtime/world.db"
    guard = path.with_name("vision.db")
    try:
        if args.study or args.study_continuity or args.study_adaptive:
            from . import experiment34, experiment342, experiment3421
            study = experiment3421.study if args.study_adaptive else (
                experiment342.study if args.study_continuity else experiment34.study)
            for row in study():
                print(json.dumps(row, ensure_ascii=False))
            return
        if args.distance_report:
            from .distance3425 import review
            review(path, say)
            return
        if args.stability_report:
            from .stability3424 import REPORT
            from .stability3424 import show as show_stability
            report = path.with_name(REPORT)
            if not report.is_file():
                raise ValueError("Нет отчёта. Сначала выполните bash start34.sh --stability Имя")
            show_stability(json.loads(report.read_text()), say)
            return
        if args.gaps:
            gap_report(path)
            return
        if args.status:
            status(path)
            return
        if is_active(path):
            raise ValueError("Сначала остановите этап 34 клавишами Ctrl+C.")
        if not (args.forget or args.reset_views) and is_active(guard):
            raise ValueError("Этап 33 использует камеру. Нажмите Ctrl+C в его терминале.")
        if args.stability or args.distance_map:
            from . import distance3425, stability3424
            measure = distance3425.study if args.distance_map else stability3424.study
            if not path.is_file() or path.is_symlink():
                raise ValueError("Для замеров нужен существующий локальный профиль.")
            with owner(path), owner(guard):
                measure(path, args.device, args.distance_map or args.stability, say)
            return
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
            pose: list[Pose] | None = None

            def describe(cv: Any, frame: Any, box: Box) -> Vector | None:
                return face34.extract(cv, frame, box, diagnostics=diagnostics, native=native, pose=pose)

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
                pose = []
                watch(path, camera, db, args.device, args.world or (world if world.is_file() else None),
                      diagnostics, native, pose)
    except KeyboardInterrupt:
        say("Камера закрыта.")
    except (ValueError, RuntimeError, OSError, sqlite3.Error, ZoneInfoNotFoundError) as exc:
        parser.exit(1, f"Индивидуальная память · {exc}\n")
