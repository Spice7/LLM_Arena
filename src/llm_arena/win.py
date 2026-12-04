"""승리 판정. 투표 해결 직후와 밤 해결 직후에 호출한다."""

from __future__ import annotations

from typing import Mapping

from .roles import Faction, Winner
from .state import PlayerState


def check_winner(players: Mapping[str, PlayerState]) -> Winner | None:
    alive = [p for p in players.values() if p.alive]
    mafia = sum(1 for p in alive if p.faction is Faction.MAFIA)
    citizens = len(alive) - mafia
    if mafia == 0:
        return Winner.CITIZEN_WIN
    if mafia >= citizens:
        return Winner.MAFIA_WIN
    return None
