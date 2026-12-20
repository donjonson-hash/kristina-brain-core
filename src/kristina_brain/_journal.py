"""Read complete, observer-scoped journals without changing the meaning of a receipt."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .state_store import StateStore

_PAGE = 64


async def journal(store: StateStore, scope: str, observer: str, cue: str) -> list[dict[str, Any]]:
    """Return newest first. Callers check the enclosing memory and dialogue revisions."""
    rows: list[dict[str, Any]] = []
    after: tuple[int, str] | None = None
    while True:
        page = await store.find_observer_page(scope, cue, observer, after=after, limit=_PAGE)
        rows.extend(page)
        if len(page) < _PAGE:
            return rows
        last = page[-1]["source"]
        after = last["revision"], last["source_id"]


async def by_source(store: StateStore, scope: str, sources: Sequence[str]) -> list[dict[str, Any]]:
    """Batch the exact lookup too, so long histories cannot exceed SQL parameter limits."""
    rows: list[dict[str, Any]] = []
    for offset in range(0, len(sources), _PAGE):
        batch = sources[offset:offset + _PAGE]
        rows.extend(await store.find_memory_entries(scope, (), source_ids=batch, limit=len(batch)))
    return rows
