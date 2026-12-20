"""
Референс-адаптер интеграции выделенного пакета `brain_core` обратно в Telegram-бота `bot.py`
репозитория kristina-revolutionary без потери текущей функциональности и без RAM-словарей.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    HTTPXChatCompletionsProvider,
    PersonaProfile,
)


class TelegramBrainRuntimeAdapter:
    """
    Заменяет в bot.py связку:
      - синхронного EmotionalCore + OrganismModes + ShadowTelemetryStore
      - глобальных RAM-словарей (last_user_activity, last_proactive, next_proactive_opportunity)
    на единый неблокирующий BrainEngine с сохранением состояния между рестартами systemd.
    """

    def __init__(self, db_path: str | None = None, *, profile: PersonaProfile = DEFAULT_PROFILE) -> None:
        resolved_db = db_path or os.getenv("KRISTINA_STATE_DB", "kristina_state.db")
        store = AsyncSQLiteStateStore(resolved_db)
        llm = HTTPXChatCompletionsProvider(
            api_key=os.getenv("BRAIN_DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_API_KEY"),
            model="deepseek-chat",
        )
        self.engine = BrainEngine(store, llm=llm, profile=profile)

    async def post_init(self) -> None:
        """Подключить в ApplicationBuilder().post_init(...) в bot.py."""
        await self.engine.start()

    async def post_shutdown(self) -> None:
        """Подключить в ApplicationBuilder().post_shutdown(...) в bot.py."""
        await self.engine.shutdown()

    async def on_telegram_message(
        self,
        *,
        chat_id: int,
        message_id: int,
        text: str,
        history: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """Вызывается в обработчике входящего сообщения Telegram."""
        return await self.engine.ingest_message(
            scope_id=f"tg:{chat_id}",
            event_id=f"msg:{message_id}",
            user_input=text,
            history=history,
        )

    async def on_minute_heartbeat(self, chat_id: int) -> dict[str, Any] | None:
        """
        Вызывается в минутном job_queue Telegram-бота.
        Возвращает решение с intention и контекстом для генерации проактивной реплики,
        либо None, если сработала политика тишины / кулдаун / ночное окно.
        """
        tick = await self.engine.heartbeat_tick(
            scope_id=f"tg:{chat_id}",
            commit_proactive_send=True,
        )
        if tick["effective_decision"]["action"] == "message":
            return tick
        return None

    async def on_proactive_sent(self, chat_id: int, reservation_id: str, message_id: int) -> dict[str, Any]:
        """После ответа Telegram сохранить оба идентификатора для повтора одной квитанции."""
        return await self.engine.confirm_proactive_delivery(
            f"tg:{chat_id}", reservation_id=reservation_id, delivery_id=f"tg:{message_id}",
        )

    async def on_proactive_cancelled(self, chat_id: int, reservation_id: str) -> dict[str, Any]:
        """Использовать при отмене или достоверном отказе отправки. Тайм-аут оставляет исход неизвестным."""
        return await self.engine.cancel_proactive_slot(f"tg:{chat_id}", reservation_id=reservation_id)
