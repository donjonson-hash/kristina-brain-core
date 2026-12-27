"""Stage 01 only. There is no command to start the experiment here."""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path


def main() -> None:
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from kristina_brain.autonomous.day02 import prepare, verify

    parser = argparse.ArgumentParser(description="Эксперимент № 2 · подготовка изолированного мира")
    command = parser.add_subparsers(dest="action", required=True)
    command.add_parser("prepare").add_argument("--source", type=Path, required=True)
    command.add_parser("verify")
    args = parser.parse_args()
    folder = root / "runtime" / "day02"
    try:
        report = prepare(args.source, folder) if args.action == "prepare" else verify(folder)
    except FileExistsError:
        parser.error("Мир уже подготовлен. Для проверки выполните python3 run_day02.py verify")
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print("Эксперимент № 2 · копии проверены · суточный отсчёт не начат")
    print(json.dumps({k: report[k] for k in ("branch_id", "captured_at", "t0", "inherited")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
