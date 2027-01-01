"""Мотивационный контур Brain Core: желание -> намерение -> план -> рефлексия.

Источник: разбор affective_core.py (REVIEW-AFFECTIVE-CORE.md, 30.12.2026). Три звена взяты
по решению Дона 30.12.2026 и исправлены по находкам А1, А2, А3, А5 того же разбора.

А1. Желание рождается ТОЛЬКО из пережитой потребности (need) и наблюдаемой ошибки предсказания.
    Рост дефицита по таймеру внутри контура запрещён (дефект оригинала: действие без единого
    стимула на t=64 с). Гомеостатический дефицит (deficit) принимается только как явно
    объявленный извне вклад с отдельным именем и нулевым весом по умолчанию.
А2. Гистерезис достижим: коммитмент расходует часть накопленного импульса (commit_consume),
    поэтому неподкреплённый всплеск снимается — X падает ниже порога отпускания
    (дефект оригинала: X рос после коммитмента и отмена не наступала).
А3. Влечение расходуется при ЛЮБОМ исходе действия, а не только при успехе
    (дефект оригинала: 245 повторов одного действия после провала без новых стимулов).

Разведение имён (А5): need — потребность в способе области (PROTOCOL-LACK-FIRST §2): открывается
наблюдаемым исходом неудачной попытки, закрывается подтверждением компетенции. deficit —
гомеостатический дефицит; объявляется вызывающей стороной, сам не растёт и в желание по
умолчанию не входит (w_deficit = 0).

Математика желания переиспользует словарь и пороги autonomous/impulse.py
(wish/hold/release; interest, readiness), чтобы не плодить новые理由-строки. Все состояния
ограничены по построению (насыщение, clamp) — BIBO. Детерминизм при фиксированных входах.
Модельное время: системные часы не используются.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Row = dict[str, Any]

VERSION = "motivation.loop.v1"

# Статусы желания — словарь autonomous/impulse.py (те же строки, не новые).
STATUS_WISH = "wish"
STATUS_HOLD = "hold"
STATUS_RELEASE = "release"
REASON_INTEREST = "interest"
REASON_UNCERTAINTY = "uncertainty"
REASON_LOW_INTEREST = "low_interest"
REASON_NO_OPEN_NEED = "no_open_need"


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def sat(x: float) -> float:
    """Гладкое насыщение [0, 1): 0 при x<=0, -> 1 при x->inf."""
    if x <= 0.0:
        return 0.0
    return x / (1.0 + x)


def hill(x: float, K: float, n: float) -> float:
    """Пороговое насыщение [0, 1): 0 при x<=0, -> 1 при x>>K."""
    if x <= 0.0:
        return 0.0
    K = max(K, 1e-9)
    xn: float = float(x ** n)
    return float(xn / (K ** n + xn))


@dataclass(frozen=True)
class MotivationParams:
    # Скорости релаксации (1/с) — как в разобранном контуре, значения предложены, не откалиброваны.
    l_desire: float = 1.4
    l_intent: float = 1.2
    l_plan: float = 1.2
    l_reflect: float = 1.0
    K_intent: float = 0.25
    n_intent: float = 2.0
    K_plan: float = 0.25
    n_plan: float = 2.0
    K_reflect: float = 0.25
    n_reflect: float = 2.0
    # Связи цикла
    w_reflection: float = 0.30      # вклад рефлексии в силу желания
    w_prediction_error: float = 0.40  # вклад |ошибки предсказания| в сигнал рефлексии
    w_deficit: float = 0.0          # вклад объявленного дефицита; 0 по умолчанию (А1)
    # Пороги желания — те же, что в impulse.appraise
    wish_threshold: float = 0.40
    min_interest: float = 0.20


def initial_state() -> Row:
    """Точный покой: все отклонения равны нулю."""
    return dict(desire=0.0, intent=0.0, plan=0.0, reflect=0.0, t=0.0)


def wish_from_need(
    need: Row | None,
    mood: Row,
    *,
    reflection: float = 0.0,
    prediction_error: float | None = None,
    deficit: float = 0.0,
    params: MotivationParams | None = None,
) -> Row:
    """Желание «найти способ в области» из пережитой потребности и состояния.

    need — запись потребности (day02_choice.needs) или None. Потребность закрыта или
    отсутствует -> желания нет (reason=no_open_need), несмотря ни на какой дефицит и
    рефлексию: контур не самовозбуждается (А1).
    deficit — гомеостатический дефицит, объявленный вызывающей стороной; вклад w_deficit
    по умолчанию 0, поэтому «инженерно заданная инициатива» не выдаётся за собственную.
    Статусы и причины — словарь impulse.appraise.
    """
    p = params or MotivationParams()
    curiosity = float(mood.get("curiosity", 0.5))
    energy = float(mood.get("energy", 0.5))
    anxiety = float(mood.get("anxiety", 0.5))

    open_need = bool(need) and not bool((need or {}).get("resolved"))
    if not open_need:
        return dict(status=STATUS_RELEASE, reason=REASON_NO_OPEN_NEED, score=0.0, interest=0.0,
                    readiness=0.0, from_reflection=0.0, from_deficit=0.0,
                    need_id=(need or {}).get("id"))

    # Неопределённость исхода: потребность открыта -> исход неизвестен (uncertainty = 1),
    # та же мера, что interest = curiosity * uncertainty в impulse.appraise.
    uncertainty = 1.0
    interest = clip(curiosity * uncertainty, 0.0, 1.0)
    readiness = clip((energy + 1.0 - anxiety) / 2.0, 0.0, 1.0)
    from_reflection = clip(p.w_reflection * max(0.0, reflection), 0.0, 1.0)
    from_deficit = clip(p.w_deficit * max(0.0, deficit), 0.0, 1.0)
    score = clip(interest * readiness + from_reflection + from_deficit, 0.0, 1.0)

    if interest < p.min_interest:
        status, reason = STATUS_RELEASE, REASON_LOW_INTEREST
    elif score >= p.wish_threshold:
        status, reason = STATUS_WISH, REASON_INTEREST
    else:
        status, reason = STATUS_HOLD, REASON_UNCERTAINTY
    return dict(status=status, reason=reason, score=round(score, 8), interest=round(interest, 8),
                readiness=round(readiness, 8), from_reflection=round(from_reflection, 8),
                from_deficit=round(from_deficit, 8), need_id=(need or {}).get("id"),
                need_section=(need or {}).get("section"))


def advance(
    state: Row,
    *,
    need: Row | None,
    mood: Row,
    dt: float,
    reflection: float = 0.0,
    prediction_error: float | None = None,
    deficit: float = 0.0,
    params: MotivationParams | None = None,
) -> Row:
    """Один шаг иерархии: желание -> намерение -> план; рефлексия замыкает цикл.

    Релаксация к ограниченным целям: при любых входах состояния остаются в [0, 1] (BIBO).
    """
    p = params or MotivationParams()
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    wish = wish_from_need(need, mood, reflection=reflection, prediction_error=prediction_error,
                          deficit=deficit, params=p)
    desire_target = wish["score"] if wish["status"] != STATUS_RELEASE else 0.0
    st = dict(state)
    st["t"] = float(st.get("t", 0.0)) + float(dt)
    st["desire"] = clip(float(st.get("desire", 0.0)) + dt * p.l_desire * (desire_target - float(st.get("desire", 0.0))), 0.0, 1.0)

    intent_target = hill(st["desire"], p.K_intent, p.n_intent)
    st["intent"] = clip(float(st.get("intent", 0.0)) + dt * p.l_intent * (intent_target - float(st.get("intent", 0.0))), 0.0, 1.0)

    plan_target = hill(st["intent"], p.K_plan, p.n_plan)
    st["plan"] = clip(float(st.get("plan", 0.0)) + dt * p.l_plan * (plan_target - float(st.get("plan", 0.0))), 0.0, 1.0)

    refl_signal = clip(
        0.5 * max(0.0, reflection) + 0.5 * (abs(prediction_error) if prediction_error is not None else 0.0),
        0.0, 1.0)
    refl_target = hill(refl_signal, p.K_reflect, p.n_reflect)
    st["reflect"] = clip(float(st.get("reflect", 0.0)) + dt * p.l_reflect * (refl_target - float(st.get("reflect", 0.0))), 0.0, 1.0)

    st["wish"] = wish
    st["version"] = VERSION
    return st


def consume(state: Row, *, success: bool, params: MotivationParams | None = None) -> Row:
    """Расход влечения после действия — при ЛЮБОМ исходе (А3).

    В оригинале желание расходовалось только при успехе, и после провала следовали сотни
    повторов того же действия без новых стимулов.
    """
    st = dict(state)
    factor = 1.0 - (0.35 if success else 0.20)
    st["desire"] = clip(float(st.get("desire", 0.0)) * factor, 0.0, 1.0)
    st["intent"] = clip(float(st.get("intent", 0.0)) * factor, 0.0, 1.0)
    st["plan"] = clip(float(st.get("plan", 0.0)) * factor, 0.0, 1.0)
    st["consumed_after"] = "success" if success else "failure"
    return st


def close_loop(
    *,
    belief: Row | None,
    prediction_error: float | None,
    mood: Row,
    need: Row | None = None,
    reflection: float = 0.0,
    params: MotivationParams | None = None,
) -> Row:
    """Замкнутый цикл: ошибка предсказания -> прогноз -> рефлексия -> желание (звено 2).

    belief — запись beliefs[key] из expectations.resolve: {positive, negative, probability}.
    Возвращает обновлённый прогноз, силу рефлексии и желание. Beta-счётчики НЕ пересчитываются
    здесь — их ведёт expectations; контур только читает их и замыкает цикл (не дублирует
    работающий механизм).
    """
    p = params or MotivationParams()
    belief = belief or {}
    probability = belief.get("probability")
    updated_prediction = float(probability) if probability is not None else None
    pe = abs(float(prediction_error)) if prediction_error is not None else 0.0
    refl_signal = clip(0.5 * max(0.0, reflection) + 0.5 * clip(pe, 0.0, 1.0), 0.0, 1.0)
    refl = hill(refl_signal, p.K_reflect, p.n_reflect)
    wish = wish_from_need(need, mood, reflection=refl, prediction_error=prediction_error, params=p)
    return dict(
        updated_prediction=updated_prediction,
        prediction_error=(None if prediction_error is None else float(prediction_error)),
        reflection_signal=round(refl_signal, 8),
        reflection=round(refl, 8),
        desire=wish,
        belief_counts=dict(positive=belief.get("positive"), negative=belief.get("negative")),
        version=VERSION,
    )


def from_expectation_state(state: Row, key: str) -> Row:
    """Читает belief и последнюю ошибку предсказания из состояния expectations (только чтение).

    Формат соответствует expectations.resolve: beliefs[key]={positive,negative,probability},
    history[-1]['prediction_error'].
    """
    beliefs = state.get("beliefs") or {}
    belief = beliefs.get(key) if key else None
    history = state.get("history") or []
    pe = None
    for item in reversed(history):
        if item.get("key") == key:
            pe = item.get("prediction_error")
            break
    return dict(belief=belief, prediction_error=pe, key=key)


# ============================================================
# Звено 3: гейт инициации действия
# ============================================================

@dataclass(frozen=True)
class GateParams:
    w_desire: float = 0.80
    w_intent: float = 0.60
    w_plan: float = 0.40
    w_urgency: float = 0.50
    w_prediction_error: float = 0.40
    effort_penalty: float = 0.40
    benefit_bonus: float = 0.50
    leak: float = 0.80
    X_max: float = 2.00
    theta_0: float = 0.55
    theta_min: float = 0.30
    theta_max: float = 0.90
    hysteresis: float = 0.15
    # А2: коммитмент стоит части накопленного импульса — иначе X держится выше порога
    # отпускания и гистерезис недостижим (дефект оригинала).
    commit_consume: float = 0.35
    commit_timeout: float = 5.0
    cooldown: float = 0.8
    min_desire: float = 0.22
    min_plan: float = 0.12
    # Снятие гистерезисом допустимо только когда вход действительно угас: иначе commit_consume
    # роняет X ниже порога отпускания при живом входе и коммитмент снимается мгновенно (поймано
    # прогоном 30.12.2026: 8 срабатываний за 8 с при устойчивом входе).
    drift_floor_to_hold: float = 0.05
    rate_limit_per_sec: float = 4.0
    adapt_lr: float = 0.15
    adapt_gain: float = 0.35
    consume_desire: float = 0.35
    consume_intent: float = 0.25
    consume_plan: float = 0.20


class ActionInitiationGate:
    """Аккумулятор намерения с утечкой, коммитментом, достижимым гистерезисом и подтверждением приёма.

    Гейт работает ПОВЕРХ существующих тормозов ядра: allow_new_action=False (governor, кулдаун,
    тишина, суточный лимит) запрещает запуск, но не отменяет остальную динамику.
    Предложение выдаётся ОДИН раз и требует подтверждения приёма (acknowledge) — контракт,
    которого не было в оригинале (там propose_action() возвращал одно и то же предложение
    каждый шаг: 245 повторов за 8 с).
    """

    def __init__(self, params: GateParams | None = None) -> None:
        self.p = params or GateParams()
        self.reset()

    def reset(self) -> None:
        self.X: float = 0.0
        self.theta: float = self.p.theta_0
        self.committed: bool = False
        self.committed_thought: str | None = None
        self.committed_action: str | None = None
        self.commit_ts: float = 0.0
        self.cooldown_until: float = 0.0
        self.success_rate: float = 0.5
        self.last_reason: str = "idle"
        self._pending: Row | None = None
        self._delivered: bool = False
        self._acknowledged: bool = False
        self._action_times: list[float] = []
        self._killed: bool = False

    # --- предложение и подтверждение приёма ---

    def propose(self) -> Row | None:
        """Возвращает предложение один раз; повторный вызов до подтверждения — None."""
        if self._killed or self._pending is None or self._delivered:
            return None
        self._delivered = True
        return dict(self._pending)

    def acknowledge(self) -> bool:
        """Подтверждение приёма предложения потребителем (ядром)."""
        if self._pending is None or not self._delivered or self._acknowledged:
            return False
        self._acknowledged = True
        return True

    @property
    def awaiting_ack(self) -> bool:
        return self._pending is not None and self._delivered and not self._acknowledged

    def release_threshold(self) -> float:
        return max(0.0, self.theta - self.p.hysteresis)

    def kill_switch(self, active: bool = True) -> None:
        self._killed = active
        if active:
            self.reset()
            self._killed = True
            self.last_reason = "killed"
        else:
            self._killed = False
            self.last_reason = "idle"

    def _form_thought_and_action(self, valence: float, arousal: float, dominance: float) -> tuple[str, str]:
        if valence > 0.15:
            return ("pursue", "approach") if dominance >= 0.45 else ("accept", "engage")
        if valence < -0.15:
            return ("confront", "confront") if dominance >= 0.45 else ("withdraw", "avoid")
        if arousal > 0.30:
            return ("explore", "explore")
        return ("orient", "orient")

    def update(
        self,
        dt: float,
        now: float,
        *,
        desire: float,
        intent: float,
        plan: float,
        prediction_error: float = 0.0,
        urgency: float = 0.0,
        effort: float = 0.0,
        benefit: float = 0.0,
        valence: float = 0.0,
        arousal: float = 0.0,
        dominance: float = 0.3,
        allow_new_action: bool = True,
    ) -> None:
        """Один такт гейта. Все таймеры — в модельном времени now."""
        p = self.p
        if self._killed:
            self.last_reason = "killed"
            return
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        drift = (
            p.w_desire * max(0.0, desire)
            + p.w_intent * max(0.0, intent)
            + p.w_plan * max(0.0, plan)
            + p.w_urgency * max(0.0, urgency)
            + p.w_prediction_error * abs(prediction_error)
            - p.effort_penalty * max(0.0, effort)
            + p.benefit_bonus * max(0.0, benefit)
        )
        drift = max(0.0, drift)

        self.X = clip(self.X + dt * (drift - p.leak * self.X), 0.0, p.X_max)

        # Держим коммитмент: таймаут, достижимый гистерезис, подтверждение приёма.
        if self.committed:
            if now - self.commit_ts > p.commit_timeout:
                self._clear_commit(now)
                self.last_reason = "commit_timeout"
                return
            # А2: гистерезис снимает коммитмент, только когда вход угас (drift ниже пола)
            # И X упал ниже порога отпускания. Иначе живой вход гасил бы коммитмент сразу.
            if self.X < self.release_threshold() and drift < p.drift_floor_to_hold:
                self._clear_commit(now)
                self.last_reason = "hysteresis_cancelled"
                return
            self.last_reason = "awaiting_ack" if self.awaiting_ack else "committed"
            return

        if now < self.cooldown_until:
            self.last_reason = "cooldown"
            return

        self._action_times = [at for at in self._action_times if now - at < 1.0]
        allow = allow_new_action and len(self._action_times) < p.rate_limit_per_sec

        if self.X >= self.theta:
            if desire < p.min_desire or plan < p.min_plan:
                self.last_reason = "below_min_drive"
                return
            if not allow:
                self.last_reason = "rate_limit" if allow_new_action else "blocked_by_brake"
                return
            thought, action = self._form_thought_and_action(valence, arousal, dominance)
            self.committed = True
            self.committed_thought = thought
            self.committed_action = action
            self.commit_ts = now
            # А2: коммитмент расходует часть накопленного импульса.
            self.X = clip(self.X * (1.0 - p.commit_consume), 0.0, p.X_max)
            self._pending = dict(type="action_proposal", ts=now, action=action, thought=thought,
                                 priority=float(self.X), confidence=float(plan), committed=True)
            self._delivered = False
            self._acknowledged = False
            self._action_times.append(now)
            self.last_reason = "triggered"
            return

        self.last_reason = "accumulating" if (drift > 1e-4 or self.X > 1e-3) else "idle"

    def _clear_commit(self, now: float) -> None:
        self.committed = False
        self.committed_thought = None
        self.committed_action = None
        self.X = 0.0
        self._pending = None
        self._delivered = False
        self._acknowledged = False
        self.cooldown_until = now + self.p.cooldown

    def complete(self, now: float, success: bool) -> None:
        """Исход действия: сброс коммитмента, расход, гомеостатическая адаптация порога."""
        p = self.p
        obs = 1.0 if success else 0.0
        self.success_rate = clip(0.75 * self.success_rate + 0.25 * obs, 0.0, 1.0)
        theta_target = clip(p.theta_0 * (1.0 + p.adapt_gain * (0.5 - self.success_rate)),
                            p.theta_min, p.theta_max)
        self.theta = clip(self.theta + p.adapt_lr * (theta_target - self.theta), p.theta_min, p.theta_max)
        self._clear_commit(now)
        self.last_reason = "completed"

    def abort(self, now: float) -> bool:
        """Отменяет выданное, но не доставленное предложение (доставка не состоялась).

        Нужен, когда потребитель не смог исполнить предложение (отказ store, ошибка
        вербализации): без этого гейт остаётся с _delivered=True и _pending, propose()
        возвращает None, и контур залипает в вечном молчании при живом желании — либо
        восстанавливается только побочным эффектом update() (гистерезис/commit_timeout),
        что не гарантировано (найдено глубоким код-ревью 30.12.2026, доказано прогоном:
        при commit_timeout=100 такт после отказа — silence навсегда).

        В отличие от complete(), адаптация порога НЕ выполняется: исхода действия не было,
        доставка не состоялась — это не успех и не неудача действия. Коммитмент снимается
        (_clear_commit) — действие не произошло.
        """
        if self._pending is None and not self._delivered:
            return False
        self._clear_commit(now)
        self.last_reason = "aborted"
        return True

    def explain(self) -> Row:
        return dict(X=float(self.X), theta=float(self.theta), release_threshold=float(self.release_threshold()),
                    committed=bool(self.committed), thought=self.committed_thought,
                    action=self.committed_action, awaiting_ack=bool(self.awaiting_ack),
                    success_rate=float(self.success_rate), reason=self.last_reason,
                    killed=bool(self._killed), version=VERSION)
