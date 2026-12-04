"""낮 토론 상태와 발언자 선정 (명세 §2.1)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from .rules import MAX_DISCUSSION_STEPS, MAX_SPEECHES_PER_DAY
from .validator import Action, ActionType


class DiscussionEndReason(str, Enum):
    ALL_PASS = "ALL_PASS"
    ALL_ENDED_OR_EXHAUSTED = "ALL_ENDED_OR_EXHAUSTED"
    MAX_STEPS = "MAX_STEPS"


@dataclass
class DiscussionState:
    participants: tuple[str, ...]  # 토론 시작 시 생존자(플레이어 순서)
    speeches_used: dict[str, int] = field(default_factory=dict)
    opportunities: dict[str, int] = field(default_factory=dict)
    passed: set[str] = field(default_factory=set)  # 임시 PASS 상태
    ended: set[str] = field(default_factory=set)
    steps: int = 0
    turn_order: list[str] = field(default_factory=list)

    @classmethod
    def start(cls, alive: Sequence[str]) -> "DiscussionState":
        participants = tuple(alive)
        return cls(
            participants=participants,
            speeches_used={p: 0 for p in participants},
            opportunities={p: 0 for p in participants},
        )

    def speeches_left(self, pid: str) -> int:
        return MAX_SPEECHES_PER_DAY - self.speeches_used[pid]

    def eligible(self) -> list[str]:
        """END하지 않았고 발언 횟수가 남은 Agent."""
        return [p for p in self.participants if p not in self.ended and self.speeches_left(p) > 0]

    def candidates(self) -> list[str]:
        """이번 발언 기회를 받을 수 있는 Agent (임시 PASS 제외)."""
        return [p for p in self.eligible() if p not in self.passed]

    def end_reason(self) -> DiscussionEndReason | None:
        if not self.eligible():
            return DiscussionEndReason.ALL_ENDED_OR_EXHAUSTED
        if not self.candidates():
            return DiscussionEndReason.ALL_PASS
        if self.steps >= MAX_DISCUSSION_STEPS:
            return DiscussionEndReason.MAX_STEPS
        return None

    def next_speaker(self, rng: random.Random) -> str:
        """당일 발언 기회를 가장 적게 받은 후보 중 무작위 (사용자 확정 2026-12-01).

        하루의 첫 기회는 모두 0회이므로 '생존자 중 무작위'와 같다.
        """
        cands = self.candidates()
        if not cands:
            raise RuntimeError("no discussion candidates")
        fewest = min(self.opportunities[p] for p in cands)
        pool = [p for p in cands if self.opportunities[p] == fewest]
        return rng.choice(pool)

    def begin_turn(self, pid: str) -> None:
        if pid not in self.candidates():
            raise RuntimeError(f"{pid} is not a discussion candidate")
        self.opportunities[pid] += 1
        self.steps += 1
        self.turn_order.append(pid)

    def apply(self, pid: str, action: Action) -> None:
        if action.type is ActionType.SPEAK:
            self.speeches_used[pid] += 1
            self.passed.clear()  # 다른 Agent들의 임시 PASS 해제
        elif action.type is ActionType.PASS:
            self.passed.add(pid)
        elif action.type is ActionType.END:
            self.ended.add(pid)
        else:
            raise ValueError(f"invalid discussion action {action.type}")

    def summary(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "speeches_used": dict(self.speeches_used),
            "opportunities": dict(self.opportunities),
            "ended": [p for p in self.participants if p in self.ended],
            "passed_at_close": [p for p in self.participants if p in self.passed],
            "turn_order": list(self.turn_order),
        }
