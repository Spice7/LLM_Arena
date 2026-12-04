"""테스트용 시나리오 도우미."""

from __future__ import annotations

import json
from typing import Any, Callable

from llm_arena.agents import PolicyAgent
from llm_arena.events import EventType, Scope
from llm_arena.roles import Role
from llm_arena.rules import PLAYER_IDS

# 고정 역할 배정: P1 마피아, P2 경찰, P3 의사, P4·P5 시민
FIXED_ROLES = {
    "P1": Role.MAFIA,
    "P2": Role.POLICE,
    "P3": Role.DOCTOR,
    "P4": Role.CITIZEN,
    "P5": Role.CITIZEN,
}

Policy = Callable[[dict[str, Any]], str]


def j(**kw: Any) -> str:
    return json.dumps(kw, ensure_ascii=False)


PASS = j(action="PASS")
END = j(action="END")
ABSTAIN = j(action="ABSTAIN")


def vote(target: str) -> str:
    return j(action="VOTE", target=target)


def phased(
    discussion: Policy | str = END,
    vote: Policy | str = ABSTAIN,
    night: Policy | str = PASS,
) -> Policy:
    """페이즈별 응답(고정 문자열 또는 함수)을 묶은 정책."""

    def pick(p: Policy | str, obs: dict[str, Any]) -> str:
        return p(obs) if callable(p) else p

    def policy(obs: dict[str, Any]) -> str:
        phase = obs["phase"]
        if phase == "DISCUSSION":
            return pick(discussion, obs)
        if phase == "VOTE":
            return pick(vote, obs)
        return pick(night, obs)

    return policy


def make_agents(policies: dict[str, Policy] | None = None, default: Policy | None = None) -> dict[str, PolicyAgent]:
    policies = policies or {}
    default = default or phased()
    return {pid: PolicyAgent(f"agent-{pid}", policies.get(pid, default)) for pid in PLAYER_IDS}


def events_of(result, type_: EventType, scope: Scope | None = None) -> list:
    return [
        e for e in result.events
        if e.type is type_ and (scope is None or e.visibility.scope is scope)
    ]


def comparable(events) -> list[dict[str, Any]]:
    """시간 값(ts, latency)을 뺀 이벤트 표현 — 결정성 비교용."""
    out = []
    for e in events:
        d = e.to_dict()
        d.pop("ts")
        if e.type is EventType.AGENT_ACTION:
            d["data"] = {k: v for k, v in d["data"].items() if k != "latency_ms"}
        out.append(d)
    return out
