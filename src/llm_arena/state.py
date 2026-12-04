"""경기 상태."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from .events import Event, EventType, Visibility
from .roles import Faction, MatchStatus, Phase, Role, Winner


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class PlayerState:
    player_id: str
    role: Role
    agent_id: str
    alive: bool = True

    @property
    def faction(self) -> Faction:
        return self.role.faction


@dataclass
class MatchState:
    match_id: str
    seed: int | None
    players: dict[str, PlayerState]  # 삽입 순서 = 플레이어 순서(P1..P5)
    day: int = 1
    phase: Phase = Phase.DISCUSSION
    events: list[Event] = field(default_factory=list)
    winner: Winner | None = None
    status: MatchStatus | None = None
    clock: Callable[[], str] = _utc_now
    listeners: list[Callable[[Event], None]] = field(default_factory=list)

    @property
    def player_ids(self) -> list[str]:
        return list(self.players)

    def alive_ids(self) -> list[str]:
        return [pid for pid, p in self.players.items() if p.alive]

    def dead_ids(self) -> list[str]:
        return [pid for pid, p in self.players.items() if not p.alive]

    def kill(self, player_id: str) -> None:
        player = self.players[player_id]
        if not player.alive:
            raise ValueError(f"{player_id} is already dead")
        player.alive = False

    def emit(self, type_: EventType, visibility: Visibility, data: dict[str, Any] | None = None) -> Event:
        event = Event(
            seq=len(self.events),
            ts=self.clock(),
            day=self.day,
            phase=self.phase,
            type=type_,
            visibility=visibility,
            data=dict(data or {}),
        )
        self.events.append(event)
        for listener in self.listeners:
            listener(event)
        return event
