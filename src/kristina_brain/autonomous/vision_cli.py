"""Local terminal presentation. Only the camera subcommand opens a video device."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from tempfile import NamedTemporaryFile
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

from .camera33 import Camera
from .vision33 import ENTER, Row, Vision, journal

REASONS = {"night": "ночное время", "cooldown": "после приветствия прошло меньше минуты",
           "reserve": "текущее состояние ядра", "brief_scenes": "прежде лицо быстро исчезало",
           "ready": "условия для приветствия выполнены"}
OUTCOMES = {"visible": "лицо видно", "not_detected": "лицо перестало определяться",
            "unknown": "недостаточно данных", None: "ожидается наблюдение"}
QUALITY = {"single": "устойчиво видно одно лицо",
           "ambiguous": "несколько совпадающих рамок в серии кадров", "unavailable": "нет сигнала",
           "unknown": "кадр неразборчив или детекторы не согласны", "no_detection": "лицо не обнаружено"}
RECEIPT = {"printed": "текст выведен", "pending": "вывод не подтверждён", "silent": "тишина"}


def say(text: str) -> str:
    print(text, flush=True)
    return "printed"


def show(row: Row) -> None:
    tag = f"Встреча {row['id']}"
    if row["event"] == "arrival":
        state = "из world.db" if row["state"]["source"] == "snapshot" else "из базового профиля"
        say(f"{tag} · {RECEIPT[row['receipt']]} · {REASONS[row['reason']]}\n"
            f"В памяти {row['previous']} · оценка видимости {row['prior']['effective']:.1%} · состояние {state}")
    elif row["event"] == "followup":
        say(f"{tag} · наблюдение · {OUTCOMES[row['outcome']]}")
    else:
        say(f"{tag} · лицо не определяется 3 с. Наблюдение продолжается.")


def save_counts(path: Path, device: int, readings: Counter[str], stats: Counter[str]) -> None:
    """One replaceable diagnostic summary per run. Never persist images or face locations."""
    data = dict(at=datetime.now(UTC).isoformat(), geometry=True, device=device, frames=readings.total(),
                readings=dict(readings), checks=dict(stats))
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream)
    os.replace(stream.name, path.with_name("vision-sensor.json"))


def status(path: Path) -> None:
    if not path.exists():
        say("Журнал встреч ещё не создан.")
        return
    sensor = path.with_name("vision-sensor.json")
    if sensor.is_file():
        report = json.loads(sensor.read_text())
        checks = Counter(report["checks"])
        say(f"Датчик · {report['at'][:19]} UTC · кадров {report['frames']} · "
            f"несколько рамок {checks['multi_raw']} · дубли {checks['duplicate']} · "
            f"подтверждена одна {checks['one_verified']} · несколько {checks['multi_verified']} · "
            f"неясно {checks['inconclusive']}")
        if report.get("geometry"):
            say(f"Разное положение дополнительных рамок · {checks['different_locations']}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        say(f"Всего встреч · {db.execute('SELECT count(*) FROM encounters').fetchone()[0]}")
        for row in db.execute("SELECT * FROM encounters ORDER BY id DESC LIMIT 10"):
            data = json.loads(row["context"])
            closure = {"interrupted": "прервано", "not_detected": "завершено", None: "открыто"}[row["closure"]]
            say(f"{row['started'][:19]} UTC · № {row['id']} · {RECEIPT[row['receipt']]} · "
                f"{REASONS[row['reason']]} · {data['prior']['effective']:.1%} · "
                f"{OUTCOMES[row['outcome']]} · {closure}")


def displayed_quality(session: Vision, quality: str, previous: str) -> str:
    """Show sustained multiple matches, and report camera failures immediately."""
    if quality == "ambiguous" and not session.repeated_multiple:
        return previous
    if quality in ("single", "no_detection"):
        if session.last is None or session.count < 3 or session.last - session.since + 1e-9 < ENTER:
            return previous
    return quality


def run(path: Path, device: int, world: Path | None) -> None:
    done = False

    def stop(*_args: object) -> None:
        nonlocal done
        done = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    with Camera(device) as camera, journal(path, device, world=world, signal=say) as session:
        say(f"Камера {device} · сверка положения рамок · остановка Ctrl+C · журнал {path}")
        if session.blocked:
            say("Предыдущая встреча прервалась. Для новой встречи оставьте кадр без лица на 3 секунды.")
        readings: Counter[str] = Counter()
        next_report = 0.0
        last, failed = "", 0
        while not done:
            sample = camera.sample()
            if done:
                break
            now = time.monotonic()
            readings[sample.quality] += 1
            events = session.feed(sample, now)
            if now >= next_report or events:
                save_counts(path, device, readings, camera.stats)
                next_report = now + 5
            current = displayed_quality(session, sample.quality, last)
            if current != last:
                last = current
                say("Датчик · " + QUALITY[last])
            for event in events:
                show(event)
                if event["event"] == "followup" and event["outcome"] == "unknown":
                    reason = QUALITY[sample.quality] if sample.quality not in ("single", "no_detection") else "нет устойчивой серии кадров"
                    if sample.quality == "ambiguous" and not session.repeated_multiple:
                        reason = "неоднозначный кадр в момент проверки"
                    say(f"Причина неопределённости · {reason}. Оценка видимости не изменилась.")
            failed = failed + 1 if sample.quality == "unavailable" else 0
            if failed >= 20:
                raise RuntimeError("Камера не возвращает кадры. Проверьте её и повторите запуск.")
            time.sleep(.15)
        save_counts(path, device, readings, camera.stats)
    say("Камера закрыта. История встреч сохранена.")


def main(path: Path) -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Brain Core 33 · локальное зрение")
    commands = parser.add_subparsers(dest="mode", required=True)
    camera = commands.add_parser("camera", help="открыть локальную камеру")
    camera.add_argument("--device", type=int, default=0)
    camera.add_argument("--world", type=Path, help="снимок состояния Autonomous, только чтение")
    commands.add_parser("status", help="последние десять встреч без включения камеры")
    args = parser.parse_args()
    try:
        if args.mode == "status":
            status(path)
        else:
            run(path, args.device, args.world)
    except (ValueError, RuntimeError, OSError, sqlite3.Error, ZoneInfoNotFoundError) as exc:
        parser.exit(1, f"Зрение · {exc}\n")
