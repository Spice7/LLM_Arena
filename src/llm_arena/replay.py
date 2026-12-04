"""경기 로그 재생: 기록된 출력으로 경기를 다시 돌려 각 턴의 Observation을 복원한다.

로그에는 Observation 자체가 저장되지 않는다(용량·누설 방지). 대신 엔진은 seed·역할·출력이
같으면 결정적으로 같은 경기를 만들므로, AGENT_ACTION의 raw_output을 순서대로 다시 넣어
재생하면 당시 에이전트가 본 Observation을 그대로 얻을 수 있다.

재생 결과가 원본과 다르면(엔진 버전 차이 등) 그 경기는 사용하지 않는다.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .agents import Agent
from .engine import run_match
from .roles import Role

_IGNORED_KEYS = ("seq", "ts")


@dataclass
class ReplayTurn:
    match_id: str
    player_id: str
    slot: str               # "A".."E" (participants의 "A:logical" 앞부분), 알 수 없으면 "?"
    agent_id: str
    role: str
    observation: dict[str, Any]
    raw_output: str
    valid: bool
    applied: dict[str, Any] | None


@dataclass
class ReplayResult:
    match_id: str
    ok: bool
    reason: str = ""
    turns: list[ReplayTurn] = field(default_factory=list)


class _ReplayAgent(Agent):
    def __init__(self, agent_id: str, outputs: Iterable[str]):
        self.agent_id = agent_id
        self.queue = deque(outputs)
        self.seen: list[tuple[dict[str, Any], str]] = []

    def act(self, observation: dict[str, Any]) -> str:
        if not self.queue:
            raise RuntimeError("replay: 기록된 출력보다 많은 턴이 요청됨")
        raw = self.queue.popleft()
        self.seen.append((json.loads(json.dumps(observation)), raw))
        return raw


def _strip(e: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in e.items() if k not in _IGNORED_KEYS}
    if out.get("type") in ("AGENT_ACTION", "AGENT_TURN"):  # 지연 시간·생성 정보·agent_id는 재생에서 달라진다
        out["data"] = {k: v for k, v in out["data"].items() if k not in ("latency_ms", "generation", "agent_id")}
    if out.get("type") in ("MATCH_SETUP", "MATCH_END"):
        out["data"] = {k: v for k, v in out["data"].items() if k not in ("metadata", "participants", "agents")}
    return out


def _comparable(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # 장애 처리·메타 정보 차이를 무시하고 게임 진행에 해당하는 이벤트만 비교
    return [_strip(e) for e in events if e.get("type") not in ("MATCH_SETUP", "MATCH_END")]


def replay_events(events: list[dict[str, Any]]) -> ReplayResult:
    setup = next((e for e in events if e.get("type") == "MATCH_SETUP"
                  and e.get("visibility", {}).get("scope") == "SERVER"), None)
    if setup is None:
        return ReplayResult("?", False, "MATCH_SETUP 없음")
    d = setup["data"]
    match_id = d.get("match_id", "?")
    end = [e for e in events if e.get("type") == "MATCH_END"]
    if not end or end[-1]["data"].get("status") not in (None, "COMPLETED"):
        return ReplayResult(match_id, False, "완료되지 않은 경기")
    participants = d.get("participants", {})
    outputs: dict[str, list[str]] = {p: [] for p in d["roles"]}
    for e in events:
        if e.get("type") == "AGENT_ACTION":
            outputs[e["data"]["player_id"]].append(e["data"]["raw_output"])
    roles = {p: Role(r) for p, r in d["roles"].items()}
    target = _comparable(events)
    agents: dict[str, _ReplayAgent] = {}
    reason = "재생 결과가 원본 로그와 다름"
    # 역할을 직접 지정한 경기(로테이션)와 seed로 배정한 경기는 난수 소비가 달라 두 방식 모두 시도한다.
    for given in (roles, None):
        agents = {p: _ReplayAgent(participants.get(p, f"replay-{p}"), outs) for p, outs in outputs.items()}
        try:
            res = run_match(match_id, agents, seed=d["seed"], roles=given)
        except Exception as exc:  # 재생 불일치(출력 부족 등)
            reason = f"재생 실패: {exc}"
            continue
        new = [e.to_dict() if hasattr(e, "to_dict") else e for e in res.events]
        if _comparable(new) == target and not any(a.queue for a in agents.values()):
            break
    else:
        return ReplayResult(match_id, False, reason)

    actions = {p: [e["data"] for e in events if e.get("type") == "AGENT_ACTION" and e["data"]["player_id"] == p]
               for p in outputs}
    turns: list[ReplayTurn] = []
    for p, agent in agents.items():
        for (obs, raw), rec in zip(agent.seen, actions[p]):
            v = rec.get("validation", {})
            turns.append(ReplayTurn(
                match_id=match_id, player_id=p, slot=str(participants.get(p, "?")).split(":")[0],
                agent_id=participants.get(p, "?"), role=d["roles"][p], observation=obs, raw_output=raw,
                valid=bool(v.get("valid")), applied=v.get("applied"),
            ))
    return ReplayResult(match_id, True, turns=turns)


def replay_file(path: str | Path) -> ReplayResult:
    events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return replay_events(events)


def iter_log_files(dirs: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        p = Path(d)
        files.extend(sorted(p.rglob("*.jsonl")) if p.is_dir() else [p])
    return [f for f in files if f.name not in ("progress.jsonl",)]


# ---------------------------------------------------------------- 발언 필터

_PID = re.compile(r"P(\d+)")
_ROLE_CLAIM = re.compile(
    r"(저는|제가|나는|내가)\s*(경찰|의사|마피아)|"
    r"(경찰|의사)(로서|으로서|입니다|이에요|예요|인데)|"
    r"(조사|보호|치료)(했|해 ?봤|한 결과)|조사 결과"
)
_NIGHT_WORDS = ("어젯밤", "밤사이", "밤 사이", "지난밤", "지난 밤", "살해", "사망", "죽었", "죽은")
_PASSIVE = ("관망", "중립", "지켜보", "경청", "신중하게", "섣불리", "침착")
_JUNK = re.compile(r"[{}\[\]`*#<>]|[A-Za-z]{4,}")


def _speech(turn: ReplayTurn) -> str | None:
    a = turn.applied or {}
    if a.get("action") != "SPEAK":
        return None
    return a.get("message")


def speech_problem(turn: ReplayTurn) -> str | None:
    """학습에 넣으면 안 되는 발언이면 이유를, 괜찮으면 None을 돌려준다(보수적으로 거른다)."""
    if not turn.valid:
        return "invalid"
    msg = _speech(turn)
    if msg is None:
        return "not_speech"
    msg = msg.strip()
    if len(msg) < 12:
        return "too_short"
    if len(msg) > 180:
        return "too_long"
    if _JUNK.search(msg):
        return "format_junk"
    if _ROLE_CLAIM.search(msg):
        return "role_claim"
    obs = turn.observation
    me = obs["self"]["player_id"]
    ids = set(obs.get("players") or [f"P{i}" for i in range(1, 6)])
    alive = set(obs.get("alive_players") or ids)
    for n in _PID.findall(msg):
        pid = f"P{n}"
        if pid not in ids:
            return "unknown_player"
        if pid == me:
            return "mentions_self"
        if pid not in alive and re.search(pid + r"님(을|이|은)?\s*(의심|마피아|수상|투표)", msg):
            return "targets_dead"
    if obs["day"] == 1 and any(w in msg for w in _NIGHT_WORDS):
        return "night_on_day1"
    if not _PID.search(msg):
        return "no_target"  # 특정 인물에 대한 판단·질문이 없는 일반론은 학습 가치가 낮다
    if sum(w in msg for w in _PASSIVE) >= 2:
        return "passive"  # 미학습 모델 특유의 '관망·중립' 반복 발언
    return None


def collect_real_speeches(
    dirs: Iterable[str | Path], *, slots: Iterable[str] = ("E",), roles: Iterable[str] = ("MAFIA", "CITIZEN"),
    log=print,
) -> tuple[list[ReplayTurn], dict[str, Any]]:
    slots, roles = set(slots), set(roles)
    kept: list[ReplayTurn] = []
    stats: dict[str, Any] = {"files": 0, "replayed": 0, "replay_failed": {}, "candidates": 0, "rejected": {}}
    seen_msgs: set[str] = set()
    for f in iter_log_files(dirs):
        stats["files"] += 1
        r = replay_file(f)
        if not r.ok:
            stats["replay_failed"][r.reason] = stats["replay_failed"].get(r.reason, 0) + 1
            continue
        stats["replayed"] += 1
        for t in r.turns:
            if t.slot not in slots or t.role not in roles or t.observation.get("phase") != "DISCUSSION":
                continue
            if _speech(t) is None:
                continue
            stats["candidates"] += 1
            why = speech_problem(t)
            msg = (_speech(t) or "").strip()
            if why is None and msg in seen_msgs:
                why = "duplicate"
            if why:
                stats["rejected"][why] = stats["rejected"].get(why, 0) + 1
                continue
            seen_msgs.add(msg)
            kept.append(t)
    stats["kept"] = len(kept)
    log(f"[real] files={stats['files']} replayed={stats['replayed']} candidates={stats['candidates']} "
        f"kept={stats['kept']} rejected={stats['rejected']} replay_failed={stats['replay_failed']}")
    return kept, stats
