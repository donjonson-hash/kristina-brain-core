"""Proactive contacts. All transitions run under the engine's per-scope transaction.

A slot consumes scheduler budget, not learning credit. Only the last confirmed
contact is eligible for the next reply. A later *reservation* cannot replace it.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from .state_store import ProactiveContact, ProactiveContactStore, ProactiveScheduleRecord


def check_id(value: str, name: str) -> None:
    if not isinstance(value, str) or not value or len(value) > 256 or value.strip() != value or "\x00" in value:
        raise ValueError(f"invalid {name}")


def attempts(schedule: ProactiveScheduleRecord, at: datetime) -> int:
    if schedule.last_proactive_at is None or at - schedule.last_proactive_at >= timedelta(hours=24):
        return 0
    return schedule.proactive_count_24h


async def supersede_pending(store: ProactiveContactStore, scope: str) -> None:
    previous = await store.get_proactive_contact(scope)
    if previous and previous.status == "pending":
        await store.save_proactive_contact(replace(previous, status="superseded"))


async def reservation(store: ProactiveContactStore, scope: str, key: str) -> ProactiveContact:
    check_id(key, "reservation_id")
    contact = await store.get_proactive_contact(scope, reservation_id=key)
    if contact is None:
        raise ValueError("unknown reservation_id")
    return contact


async def resolve_receipt(
    store: ProactiveContactStore,
    schedule: ProactiveScheduleRecord,
    *,
    scope: str,
    affect: str,
    at: datetime,
    reservation_id: str | None,
    delivery_id: str | None,
) -> tuple[ProactiveContact, bool]:
    """Return the contact and whether this delivery needs a new budget slot.

    A receipt replay returns the original delivered contact, even after new slots.
    Legacy external reports without either ID are assertions of delivery. Keep
    compatibility with the original claim + report sequence during its cooldown.
    """
    if delivery_id is not None:
        check_id(delivery_id, "delivery_id")
        existing = await store.get_proactive_contact(scope, delivery_id=delivery_id)
        if existing:
            if reservation_id is not None and existing.reservation_id != reservation_id:
                raise ValueError("delivery_id already bound to another reservation")
            if existing.affect_scope != affect:
                raise ValueError("affect_scope mismatch")
            return existing, False

    if reservation_id is not None:
        pending = await reservation(store, scope, reservation_id)
        if pending.status != "pending":
            raise ValueError(f"reservation is {pending.status}")
    else:
        latest = await store.get_proactive_contact(scope)
        if latest and latest.status == "pending" and schedule.next_opportunity_at and at < schedule.next_opportunity_at:
            if delivery_id is not None:
                raise ValueError("reservation_id required for pending slot")
            pending = latest
        else:
            await supersede_pending(store, scope)
            return ProactiveContact(scope, uuid4().hex, affect, "pending", at), True
    if pending.affect_scope != affect:
        raise ValueError("affect_scope mismatch")
    if at < pending.reserved_at:
        raise ValueError("delivery precedes reservation")
    return pending, False


def receipt_result(
    contact: ProactiveContact, schedule: ProactiveScheduleRecord, *, applied: bool,
) -> dict[str, Any]:
    return {
        "scope_id": contact.scope_id,
        "reservation_id": contact.reservation_id,
        "delivery_id": contact.delivery_id,
        "delivered_at": contact.delivered_at.isoformat() if contact.delivered_at else None,
        "applied": applied,
        "duplicate": not applied,
        "last_proactive_at": schedule.last_proactive_at.isoformat() if schedule.last_proactive_at else None,
        "next_opportunity_at": schedule.next_opportunity_at.isoformat() if schedule.next_opportunity_at else None,
        "proactive_count_24h": schedule.proactive_count_24h,
    }
