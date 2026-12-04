"""5경기 역할 순환 평가 세트 (명세 §6).

- 5경기 = 역할 순환 1세트. 각 Adapter는 마피아·경찰·의사 각 1회, 일반 시민 2회.
- 경기마다 Agent 기억 초기화(새 MatchState, begin_match), 엔진은 결과와 로그를 누적 저장.
- 세트 진행 중 Adapter 가중치를 바꾸는 코드는 없다(명세: 업데이트 금지).

좌석 배치(구현 제안): Adapter 슬롯 A~E를 매 경기 P1~P5에 고정 배치한다.
P-ID는 이름표일 뿐이고 발언 순서는 엔진이 무작위로 정하므로 좌석 효과는 작다고 보고 단순한 안을 택했다.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .agents import Agent
from .engine import MatchResult, run_match
from .evaluation import summarize_matches
from .roles import Role
from .rules import PLAYER_IDS, ROLE_COMPOSITION

ADAPTER_SLOTS: tuple[str, ...] = ("A", "B", "C", "D", "E")

M, P, D, C = Role.MAFIA, Role.POLICE, Role.DOCTOR, Role.CITIZEN

# 명세 §6의 확정 예시 배치표: 행 = 경기, 열 = Adapter A~E
ROTATION: tuple[tuple[Role, ...], ...] = (
    (M, P, D, C, C),
    (C, M, P, D, C),
    (C, C, M, P, D),
    (D, C, C, M, P),
    (P, D, C, C, M),
)


def validate_rotation(table: Sequence[Sequence[Role]] = ROTATION) -> None:
    """각 경기(행)의 구성과 각 Adapter(열)의 역할 분포를 검사한다."""
    if len(table) != 5 or any(len(row) != 5 for row in table):
        raise ValueError("rotation must be 5 matches × 5 adapters")
    for i, row in enumerate(table):
        if Counter(row) != Counter(ROLE_COMPOSITION):
            raise ValueError(f"match {i + 1} composition invalid: {row}")
    expected = Counter({M: 1, P: 1, D: 1, C: 2})
    for col in range(5):
        if Counter(row[col] for row in table) != expected:
            raise ValueError(f"adapter {ADAPTER_SLOTS[col]} role distribution invalid")


def seating(match_index: int) -> dict[str, str]:
    """player_id → adapter slot."""
    return dict(zip(PLAYER_IDS, ADAPTER_SLOTS))


def roles_for_match(match_index: int, table: Sequence[Sequence[Role]] = ROTATION) -> dict[str, Role]:
    seats = seating(match_index)
    row = table[match_index]
    return {pid: row[ADAPTER_SLOTS.index(slot)] for pid, slot in seats.items()}


@dataclass
class RotationSetResult:
    set_id: str
    matches: list[MatchResult] = field(default_factory=list)
    seat_maps: list[dict[str, str]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def run_rotation_set(
    set_id: str,
    agents_by_slot: Mapping[str, Agent],
    *,
    seed: int | None = None,
    log_dir: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    table: Sequence[Sequence[Role]] = ROTATION,
) -> RotationSetResult:
    """5경기를 순서대로 실행한다. log_dir가 있으면 경기별 JSONL과 summary.json을 저장한다."""
    validate_rotation(table)
    if set(agents_by_slot) != set(ADAPTER_SLOTS):
        raise ValueError(f"agents_by_slot must be keyed by {ADAPTER_SLOTS}")

    out = RotationSetResult(set_id=set_id)
    log_root = Path(log_dir) if log_dir is not None else None
    for i in range(len(table)):
        seats = seating(i)
        match_id = f"{set_id}-m{i + 1}"
        agents = {pid: agents_by_slot[slot] for pid, slot in seats.items()}
        match_seed = None if seed is None else seed * 1000 + i
        meta = {
            **dict(metadata or {}),
            "set_id": set_id,
            "match_index": i + 1,
            "adapter_slots": seats,
        }
        log_path = log_root / f"{match_id}.jsonl" if log_root else None
        result = run_match(match_id, agents, seed=match_seed, roles=roles_for_match(i, table),
                           metadata=meta, log_path=log_path)
        out.matches.append(result)
        out.seat_maps.append(seats)

    out.summary = summarize_matches(
        [[e.to_dict() for e in m.events] for m in out.matches],
        set_id=set_id,
    )
    if log_root:
        log_root.mkdir(parents=True, exist_ok=True)
        (log_root / "summary.json").write_text(
            json.dumps(out.summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return out
