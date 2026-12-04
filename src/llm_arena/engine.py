"""경기 진행기: 낮 토론 → 투표 → 밤, 최대 6일.

엔진은 LLM·DB·UI에 의존하지 않는다. Agent는 agents.Agent 인터페이스만 따르면 된다.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .agents import Agent
from .discussion import DiscussionState
from .events import Event, EventType, Visibility
from .night import resolve_night
from .observation import build_observation
from .roles import MatchStatus, Phase, Role, Winner
from .rules import (
    MAX_DAYS,
    MAX_DISCUSSION_STEPS,
    MAX_SPEECHES_PER_DAY,
    NIGHT_ROLES,
    PLAYER_IDS,
    ROLE_COMPOSITION,
)
from .state import MatchState, PlayerState, _utc_now
from .validator import Action, ActionContext, ActionType, ValidationResult, validate
from .voting import VoteOutcome, decide, tally
from .win import check_winner


class _SystemFailure(Exception):
    def __init__(self, player_id: str, agent_id: str, cause: BaseException):
        super().__init__(f"{player_id}/{agent_id}: {cause!r}")
        self.player_id = player_id
        self.agent_id = agent_id
        self.cause = cause


class _MatchOver(Exception):
    pass


def assign_roles(rng: random.Random, player_ids: tuple[str, ...] = PLAYER_IDS) -> dict[str, Role]:
    roles = list(ROLE_COMPOSITION)
    rng.shuffle(roles)
    return dict(zip(player_ids, roles))


def _check_roles(roles: Mapping[str, Role]) -> None:
    if set(roles) != set(PLAYER_IDS):
        raise ValueError(f"roles must cover exactly {PLAYER_IDS}")
    if Counter(roles.values()) != Counter(ROLE_COMPOSITION):
        raise ValueError("role composition must be MAFIA 1 / POLICE 1 / DOCTOR 1 / CITIZEN 2")


@dataclass
class MatchResult:
    match_id: str
    seed: int | None
    status: MatchStatus
    winner: Winner | None
    final_day: int
    roles: dict[str, Role]
    participants: dict[str, str]  # player_id → agent_id
    events: list[Event] = field(default_factory=list)
    error: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        invalid = [
            e for e in self.events
            if e.type is EventType.AGENT_ACTION and not e.data["validation"]["valid"]
        ]
        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "status": self.status.value,
            "winner": self.winner.value if self.winner else None,
            "final_day": self.final_day,
            "roles": {p: r.value for p, r in self.roles.items()},
            "participants": dict(self.participants),
            "invalid_outputs": len(invalid),
            "error": self.error,
        }

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        return path


class MatchRunner:
    def __init__(
        self,
        match_id: str,
        agents: Mapping[str, Agent],
        *,
        seed: int | None = None,
        roles: Mapping[str, Role] | None = None,
        metadata: Mapping[str, Any] | None = None,
        clock: Callable[[], str] = _utc_now,
        event_sink: Callable[[Event], None] | None = None,
    ):
        if set(agents) != set(PLAYER_IDS):
            raise ValueError(f"agents must be keyed by {PLAYER_IDS}")
        self.rng = random.Random(seed)
        if roles is None:
            roles = assign_roles(self.rng)
        _check_roles(roles)
        self.agents = {pid: agents[pid] for pid in PLAYER_IDS}
        self.metadata = dict(metadata or {})
        players = {
            pid: PlayerState(player_id=pid, role=roles[pid], agent_id=self.agents[pid].agent_id)
            for pid in PLAYER_IDS
        }
        self.state = MatchState(match_id=match_id, seed=seed, players=players, clock=clock)
        if event_sink is not None:
            self.state.listeners.append(event_sink)

    # ------------------------------------------------------------------ run
    def run(self) -> MatchResult:
        s = self.state
        s.emit(
            EventType.MATCH_SETUP,
            Visibility.server(),
            {
                "match_id": s.match_id,
                "seed": s.seed,
                "roles": {p: pl.role.value for p, pl in s.players.items()},
                "participants": {p: pl.agent_id for p, pl in s.players.items()},
                "metadata": self.metadata,
            },
        )
        s.emit(EventType.MATCH_START, Visibility.public(), {"players": s.player_ids, "max_days": MAX_DAYS})
        for pid, pl in s.players.items():
            s.emit(
                EventType.ROLE_ASSIGNED,
                Visibility.private(pid),
                {"player_id": pid, "role": pl.role.value, "faction": pl.faction.value},
            )
        for pid, agent in self.agents.items():
            agent.begin_match(s.match_id, pid)

        error = None
        try:
            while True:
                self._discussion()
                self._vote()
                self._night()
                if s.day >= MAX_DAYS:
                    s.winner = Winner.DRAW
                    raise _MatchOver
                s.day += 1
        except _MatchOver:
            s.status = MatchStatus.COMPLETED
        except _SystemFailure as fail:
            s.status = MatchStatus.ABORTED
            s.winner = None
            error = {
                "player_id": fail.player_id,
                "agent_id": fail.agent_id,
                "error_class": type(fail.cause).__name__,
                "message": str(fail.cause),
                "day": s.day,
                "phase": s.phase.value,
            }
            s.emit(EventType.MATCH_ABORTED, Visibility.server(), error)

        s.phase = Phase.FINISHED
        if s.status is MatchStatus.COMPLETED:
            s.emit(EventType.MATCH_END, Visibility.public(), {"winner": s.winner.value})
        # 서버용 MATCH_END는 항상 로그의 마지막 줄이다(관전 서버가 스트림 종료 신호로 사용).
        s.emit(
            EventType.MATCH_END,
            Visibility.server(),
            {
                "status": s.status.value,
                "winner": s.winner.value if s.winner else None,
                "final_day": s.day,
                "roles": {p: pl.role.value for p, pl in s.players.items()},
                "alive": s.alive_ids(),
            },
        )

        return MatchResult(
            match_id=s.match_id,
            seed=s.seed,
            status=s.status,
            winner=s.winner,
            final_day=s.day,
            roles={p: pl.role for p, pl in s.players.items()},
            participants={p: pl.agent_id for p, pl in s.players.items()},
            events=list(s.events),
            error=error,
        )

    # ------------------------------------------------------------- helpers
    def _context(self, pid: str, **kw: Any) -> ActionContext:
        s = self.state
        return ActionContext(
            phase=s.phase,
            actor=pid,
            role=s.players[pid].role,
            players=tuple(s.player_ids),
            alive=tuple(s.alive_ids()),
            **kw,
        )

    def _observe(self, pid: str, ctx: ActionContext, phase_context: dict[str, Any]) -> dict[str, Any]:
        allowed = ctx.allowed()
        targets: list[str] = []
        for a in allowed:
            for t in ctx.valid_targets(a):
                if t not in targets:
                    targets.append(t)
        return build_observation(
            self.state, pid, allowed_actions=allowed, valid_targets=targets, phase_context=phase_context
        )

    def _ask(
        self, pid: str, observation: dict[str, Any], ctx: ActionContext, log_context: dict[str, Any]
    ) -> ValidationResult:
        agent = self.agents[pid]
        self.state.emit(
            EventType.AGENT_TURN,
            Visibility.server(),
            {"player_id": pid, "agent_id": agent.agent_id, "context": log_context},
        )
        start = time.perf_counter()
        try:
            raw = agent.act(observation)
        except Exception as exc:  # 모델 출력이 아닌 실패 → 시스템 장애
            raise _SystemFailure(pid, agent.agent_id, exc) from exc
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        result = validate(raw, ctx)
        data: dict[str, Any] = {
            "player_id": pid,
            "agent_id": agent.agent_id,
            "role": self.state.players[pid].role.value,
            "context": log_context,
            "raw_output": raw if isinstance(raw, str) else repr(raw),
            "validation": result.to_dict(),
            "latency_ms": latency_ms,
        }
        info = getattr(agent, "last_call_info", None)  # LLM Agent: 토큰 수·추론 시간 등
        if info:
            data["generation"] = dict(info)
        self.state.emit(EventType.AGENT_ACTION, Visibility.server(), data)
        return result

    def _check_win(self) -> None:
        winner = check_winner(self.state.players)
        if winner is not None:
            self.state.winner = winner
            raise _MatchOver

    # ---------------------------------------------------------- discussion
    def _discussion(self) -> None:
        s = self.state
        s.phase = Phase.DISCUSSION
        s.emit(EventType.PHASE_START, Visibility.public(), {"phase": s.phase.value, "day": s.day})
        ds = DiscussionState.start(s.alive_ids())

        while (reason := ds.end_reason()) is None:
            pid = ds.next_speaker(self.rng)
            ds.begin_turn(pid)
            ctx = self._context(pid, speeches_left=ds.speeches_left(pid))
            obs = self._observe(
                pid,
                ctx,
                {
                    "step": ds.steps,
                    "max_steps": MAX_DISCUSSION_STEPS,
                    "remaining_speeches": ds.speeches_left(pid),
                    "max_speeches_per_day": MAX_SPEECHES_PER_DAY,
                },
            )
            result = self._ask(
                pid,
                obs,
                ctx,
                {
                    "step": ds.steps,
                    "opportunity": ds.opportunities[pid],
                    "speeches_used_before": ds.speeches_used[pid],
                },
            )
            action = result.applied
            ds.apply(pid, action)
            if action.type is ActionType.SPEAK:
                s.emit(EventType.SPEECH, Visibility.public(), {"player_id": pid, "message": action.message})
            elif action.type is ActionType.PASS:
                s.emit(EventType.PLAYER_PASSED, Visibility.public(), {"player_id": pid})
            else:
                s.emit(EventType.PLAYER_ENDED_DISCUSSION, Visibility.public(), {"player_id": pid})

        s.emit(EventType.DISCUSSION_CLOSED, Visibility.server(), {"reason": reason.value, **ds.summary()})

    # ---------------------------------------------------------------- vote
    def _vote(self) -> None:
        s = self.state
        s.phase = Phase.VOTE
        s.emit(EventType.PHASE_START, Visibility.public(), {"phase": s.phase.value, "day": s.day})

        candidates: list[str] | None = None
        round_no = 1
        while True:
            s.emit(
                EventType.VOTE_ROUND_START,
                Visibility.public(),
                {"round": round_no, "revote_candidates": candidates},
            )
            voters = s.alive_ids()
            # 이번 라운드의 모든 Observation을 먼저 만든다: 다른 Agent의 선택이 섞일 수 없다.
            prepared = []
            for pid in voters:
                ctx = self._context(pid, revote_candidates=candidates)
                phase_ctx: dict[str, Any] = {"round": round_no}
                if candidates is not None:
                    phase_ctx["revote_candidates"] = list(candidates)
                prepared.append((pid, ctx, self._observe(pid, ctx, phase_ctx)))
            ballots: dict[str, Action] = {}
            for pid, ctx, obs in prepared:
                ballots[pid] = self._ask(pid, obs, ctx, {"round": round_no}).applied

            t = tally(ballots, s.player_ids)
            s.emit(
                EventType.VOTE_RESULT,
                Visibility.public(),
                {"round": round_no, "ballots": t.ballots, "counts": t.counts, "abstentions": t.abstentions},
            )
            decision = decide(t, round_no)
            if decision.outcome is VoteOutcome.REVOTE:
                candidates = decision.revote_candidates
                round_no = 2
                continue
            if decision.outcome is VoteOutcome.ELIMINATED:
                s.kill(decision.eliminated)  # type: ignore[arg-type]
                s.emit(
                    EventType.PLAYER_ELIMINATED,
                    Visibility.public(),
                    {"player_id": decision.eliminated, "cause": "VOTE", "round": round_no},
                )
            else:
                s.emit(
                    EventType.NO_ELIMINATION,
                    Visibility.public(),
                    {"round": round_no, "reason": decision.reason.value},  # type: ignore[union-attr]
                )
            break

        self._check_win()

    # --------------------------------------------------------------- night
    def _night(self) -> None:
        s = self.state
        s.phase = Phase.NIGHT
        s.emit(EventType.PHASE_START, Visibility.public(), {"phase": s.phase.value, "day": s.day})

        actors = [pid for pid in s.alive_ids() if s.players[pid].role in NIGHT_ROLES]
        # 모든 능력자가 같은 밤 시작 상태를 보도록 Observation을 먼저 만든다.
        prepared = []
        for pid in actors:
            ctx = self._context(pid)
            prepared.append((pid, ctx, self._observe(pid, ctx, {"night": s.day})))
        actions: dict[str, Action] = {}
        for pid, ctx, obs in prepared:
            actions[pid] = self._ask(pid, obs, ctx, {"night": s.day}).applied

        res = resolve_night(s.players, actions)
        if res.killed is not None:
            s.kill(res.killed)
        s.emit(EventType.NIGHT_RESOLUTION, Visibility.server(), {"night": s.day, **res.to_dict()})

        # 각 능력자 본인의 행동 기록 (생존자에게만). 보호 성공 여부는 알려주지 않는다.
        for pid, action in actions.items():
            if not s.players[pid].alive:
                continue
            record: dict[str, Any] = {"night": s.day, **action.to_dict()}
            if pid == res.investigator and res.police_result_delivered:
                record["result"] = res.investigate_result
            s.emit(EventType.NIGHT_ACTION_RECORD, Visibility.private(pid), record)

        # 공개 결과는 사망자 이름뿐. 공격 미실행과 보호 성공은 똑같이 '사망자 없음'.
        s.emit(
            EventType.NIGHT_RESULT,
            Visibility.public(),
            {"night": s.day, "deaths": [res.killed] if res.killed else []},
        )
        self._check_win()


class JsonlEventWriter:
    """이벤트가 생길 때마다 JSONL 한 줄을 쓰고 바로 flush한다 (실시간 관전 서버가 따라 읽음)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")

    def __call__(self, event: Event) -> None:
        self._f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "JsonlEventWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def run_match(
    match_id: str,
    agents: Mapping[str, Agent],
    *,
    seed: int | None = None,
    roles: Mapping[str, Role] | None = None,
    metadata: Mapping[str, Any] | None = None,
    log_path: str | Path | None = None,
) -> MatchResult:
    """한 경기를 실행한다. log_path를 주면 이벤트를 실시간으로 JSONL에 기록한다."""
    if log_path is None:
        return MatchRunner(match_id, agents, seed=seed, roles=roles, metadata=metadata).run()
    with JsonlEventWriter(log_path) as writer:
        return MatchRunner(match_id, agents, seed=seed, roles=roles, metadata=metadata, event_sink=writer).run()
