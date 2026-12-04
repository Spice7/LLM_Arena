"""Agent별 Observation 구성 (명세 §4.1).

서버 이벤트 로그에서 해당 Agent에게 허용된 이벤트만 골라 구조화된 dict로 만든다.
타인의 실제 역할·밤 행동·조사 결과, 원본 모델 출력, 검증 오류는 절대 포함하지 않는다.
이 dict가 이후 Prompt Builder(텍스트 템플릿)의 입력이 된다.
"""

from __future__ import annotations

from typing import Any, Sequence

from .events import Scope
from .state import MatchState
from .validator import ActionType


def build_observation(
    state: MatchState,
    player_id: str,
    *,
    allowed_actions: Sequence[ActionType],
    valid_targets: Sequence[str] = (),
    phase_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    player = state.players[player_id]
    if not player.alive:
        raise ValueError(f"dead player {player_id} must not receive an observation")

    public_history: list[dict[str, Any]] = []
    private_history: list[dict[str, Any]] = []
    for event in state.events:
        if not event.visibility.visible_to(player_id):
            continue
        if event.visibility.scope is Scope.PUBLIC:
            public_history.append(event.to_agent_view())
        else:
            private_history.append(event.to_agent_view())

    return {
        "match_id": state.match_id,
        "day": state.day,
        "phase": state.phase.value,
        "self": {
            "player_id": player_id,
            "role": player.role.value,
            "faction": player.faction.value,
        },
        "players": state.player_ids,
        "alive_players": state.alive_ids(),
        "dead_players": state.dead_ids(),
        "phase_context": dict(phase_context or {}),
        "allowed_actions": [a.value for a in allowed_actions],
        "valid_targets": list(valid_targets),
        "public_history": public_history,
        "private_history": private_history,
    }
