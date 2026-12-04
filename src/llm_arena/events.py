"""이벤트 로그와 공개 범위.

모든 상태 변경은 Event로 기록된다. 서버 로그에는 전부 남기고,
Agent에게는 visible_to()가 허용한 이벤트만 to_agent_view()로 전달한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .roles import Phase


class Scope(str, Enum):
    PUBLIC = "PUBLIC"  # 모든 생존 Agent
    PRIVATE = "PRIVATE"  # 특정 Agent 본인만
    SERVER = "SERVER"  # Agent에게 절대 전달하지 않음


@dataclass(frozen=True)
class Visibility:
    scope: Scope
    player_id: str | None = None

    @classmethod
    def public(cls) -> "Visibility":
        return cls(Scope.PUBLIC)

    @classmethod
    def private(cls, player_id: str) -> "Visibility":
        return cls(Scope.PRIVATE, player_id)

    @classmethod
    def server(cls) -> "Visibility":
        return cls(Scope.SERVER)

    def visible_to(self, player_id: str) -> bool:
        if self.scope is Scope.PUBLIC:
            return True
        return self.scope is Scope.PRIVATE and self.player_id == player_id

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"scope": self.scope.value}
        if self.player_id is not None:
            d["player_id"] = self.player_id
        return d


class EventType(str, Enum):
    # 서버 전용
    MATCH_SETUP = "MATCH_SETUP"
    AGENT_TURN = "AGENT_TURN"  # Agent 호출 직전 (실시간 관전의 '생각 중' 표시용)
    AGENT_ACTION = "AGENT_ACTION"
    DISCUSSION_CLOSED = "DISCUSSION_CLOSED"
    NIGHT_RESOLUTION = "NIGHT_RESOLUTION"
    MATCH_ABORTED = "MATCH_ABORTED"
    # 개인
    ROLE_ASSIGNED = "ROLE_ASSIGNED"
    NIGHT_ACTION_RECORD = "NIGHT_ACTION_RECORD"
    # 공개
    MATCH_START = "MATCH_START"
    PHASE_START = "PHASE_START"
    SPEECH = "SPEECH"
    PLAYER_PASSED = "PLAYER_PASSED"
    PLAYER_ENDED_DISCUSSION = "PLAYER_ENDED_DISCUSSION"
    VOTE_ROUND_START = "VOTE_ROUND_START"
    VOTE_RESULT = "VOTE_RESULT"
    PLAYER_ELIMINATED = "PLAYER_ELIMINATED"
    NO_ELIMINATION = "NO_ELIMINATION"
    NIGHT_RESULT = "NIGHT_RESULT"
    MATCH_END = "MATCH_END"


@dataclass(frozen=True)
class Event:
    seq: int
    ts: str
    day: int
    phase: Phase
    type: EventType
    visibility: Visibility
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """서버 로그용 전체 표현."""
        return {
            "seq": self.seq,
            "ts": self.ts,
            "day": self.day,
            "phase": self.phase.value,
            "type": self.type.value,
            "visibility": self.visibility.to_dict(),
            "data": self.data,
        }

    def to_agent_view(self) -> dict[str, Any]:
        """Agent에게 보여줄 표현.

        seq와 ts는 넣지 않는다. 전역 순번의 빈틈이나 처리 시간으로
        서버 전용 이벤트 수(예: 그날 밤 행동한 능력자 수)를 추론할 수 있기 때문이다.
        """
        return {
            "day": self.day,
            "phase": self.phase.value,
            "type": self.type.value,
            "data": self.data,
        }
