"""Привязка журнала прогона к коду: sha256 драйвера и задействованных модулей.

Введено по находке Р-1 независимого ревью 30.12.2026 (обязательство, принятое ещё по
находке Н-5 предыдущего ревью, но не исполненное в блоке из двенадцати журналов).
Архивные журналы не переписываются: поле появляется в журналах, начиная с этого момента.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

VERSION = "code-hash.v1"


def file_sha256(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(root: str | Path, extra: Iterable[str | Path] = ()) -> dict[str, Any]:
    """sha256 всех .py файлов src/ и перечисленных дополнительных файлов."""
    root = Path(root)
    out: dict[str, Any] = {"version": VERSION, "files": {}}
    targets: list[Path] = sorted((root / "src").rglob("*.py"))
    for e in extra:
        p = Path(e)
        targets.append(p if p.is_absolute() else root / p)
    for p in targets:
        digest = file_sha256(p)
        if digest is not None:
            try:
                key = str(p.relative_to(root))
            except ValueError:
                key = str(p)
            out["files"][key] = digest
    out["file_count"] = len(out["files"])
    return out
