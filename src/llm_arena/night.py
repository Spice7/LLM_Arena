"""밤 행동 일괄 처리 (명세 §2.3). 개념적 순서: 조사 → 보호 → 공격."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping

from .roles import Faction, Role
from .state import PlayerState
from .validator import Action, ActionType


@dataclass(frozen=True)
class NightResolution:
    investigator: str | None
    investigate_target: str | None
    investigate_result: str | None  # "MAFIA" | "NOT_MAFIA"
    protect_target: str | None
    attack_target: str | None
    killed: str | None
    attack_blocked: bool
    police_result_delivered: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_night(players: Mapping[str, PlayerState], actions: Mapping[str, Action]) -> NightResolution:
    """밤 시작 시점 상태 기준으로 수집된 행동을 한꺼번에 해결한다. players는 변경하지 않는다."""
    investigator = investigate_target = investigate_result = None
    protect_target = attack_target = None

    for actor, action in actions.items():
        role = players[actor].role
        if action.type is ActionType.PASS:
            continue
        if role is Role.POLICE and action.type is ActionType.INVESTIGATE:
            investigator = actor
            investigate_target = action.target
        elif role is Role.DOCTOR and action.type is ActionType.PROTECT:
            protect_target = action.target
        elif role is Role.MAFIA and action.type is ActionType.ATTACK:
            attack_target = action.target
        else:
            raise ValueError(f"{actor} ({role.value}) cannot {action.type.value}")

    # 조사
    if investigate_target is not None:
        is_mafia = players[investigate_target].faction is Faction.MAFIA
        investigate_result = "MAFIA" if is_mafia else "NOT_MAFIA"

    # 보호 → 공격
    killed = None
    attack_blocked = False
    if attack_target is not None:
        if attack_target == protect_target:
            attack_blocked = True
        else:
            killed = attack_target

    # 결과는 모든 처리 후 '생존한' 경찰에게만
    delivered = investigator is not None and investigator != killed

    return NightResolution(
        investigator=investigator,
        investigate_target=investigate_target,
        investigate_result=investigate_result,
        protect_target=protect_target,
        attack_target=attack_target,
        killed=killed,
        attack_blocked=attack_blocked,
        police_result_delivered=delivered,
    )
