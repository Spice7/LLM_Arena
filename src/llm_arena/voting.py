"""투표 집계와 결과 결정 (명세 §2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from .validator import Action, ActionType


class VoteOutcome(str, Enum):
    ELIMINATED = "ELIMINATED"
    REVOTE = "REVOTE"
    NO_ELIMINATION = "NO_ELIMINATION"


class NoEliminationReason(str, Enum):
    NO_VALID_VOTES = "NO_VALID_VOTES"  # 사용자 확정 2026-12-01: 0표는 탈락 없이 종료
    REVOTE_TIE = "REVOTE_TIE"


@dataclass(frozen=True)
class VoteTally:
    ballots: dict[str, dict[str, Any]]  # 투표자 → {"choice": VOTE|ABSTAIN, "target": id|None}
    counts: dict[str, int]  # 득표한 후보 → 득표수 (기권은 후보 아님)
    abstentions: int
    valid_votes: int
    leaders: list[str]


@dataclass(frozen=True)
class VoteDecision:
    outcome: VoteOutcome
    eliminated: str | None = None
    revote_candidates: list[str] | None = None
    reason: NoEliminationReason | None = None


def tally(ballots: Mapping[str, Action], player_order: Sequence[str]) -> VoteTally:
    counts: dict[str, int] = {}
    abstentions = 0
    public: dict[str, dict[str, Any]] = {}
    for voter in player_order:
        if voter not in ballots:
            continue
        action = ballots[voter]
        if action.type is ActionType.VOTE:
            counts[action.target] = counts.get(action.target, 0) + 1  # type: ignore[index]
            public[voter] = {"choice": "VOTE", "target": action.target}
        elif action.type is ActionType.ABSTAIN:
            abstentions += 1
            public[voter] = {"choice": "ABSTAIN", "target": None}
        else:
            raise ValueError(f"invalid ballot {action.type}")
    ordered = {p: counts[p] for p in player_order if p in counts}
    valid = sum(ordered.values())
    top = max(ordered.values(), default=0)
    leaders = [p for p, c in ordered.items() if c == top] if top > 0 else []
    return VoteTally(public, ordered, abstentions, valid, leaders)


def decide(t: VoteTally, round_no: int) -> VoteDecision:
    if t.valid_votes == 0:
        return VoteDecision(VoteOutcome.NO_ELIMINATION, reason=NoEliminationReason.NO_VALID_VOTES)
    if len(t.leaders) == 1:
        return VoteDecision(VoteOutcome.ELIMINATED, eliminated=t.leaders[0])
    if round_no == 1:
        return VoteDecision(VoteOutcome.REVOTE, revote_candidates=list(t.leaders))
    return VoteDecision(VoteOutcome.NO_ELIMINATION, reason=NoEliminationReason.REVOTE_TIE)
