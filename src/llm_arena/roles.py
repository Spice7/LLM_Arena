"""역할·진영·페이즈·결과 열거형."""

from __future__ import annotations

from enum import Enum


class Faction(str, Enum):
    MAFIA = "MAFIA"
    CITIZEN = "CITIZEN"


class Role(str, Enum):
    MAFIA = "MAFIA"
    POLICE = "POLICE"
    DOCTOR = "DOCTOR"
    CITIZEN = "CITIZEN"

    @property
    def faction(self) -> Faction:
        return Faction.MAFIA if self is Role.MAFIA else Faction.CITIZEN


class Phase(str, Enum):
    DISCUSSION = "DISCUSSION"
    VOTE = "VOTE"
    NIGHT = "NIGHT"
    FINISHED = "FINISHED"


class Winner(str, Enum):
    CITIZEN_WIN = "CITIZEN_WIN"
    MAFIA_WIN = "MAFIA_WIN"
    DRAW = "DRAW"


class MatchStatus(str, Enum):
    """경기 진행 상태. 시스템 장애로 중단된 경기(ABORTED)는 승·패·무 어디에도 넣지 않는다."""

    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"
