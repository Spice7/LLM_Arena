"""경기 로그로부터 평가 지표를 계산한다 (명세 §6, §6.1).

입력은 이벤트 dict 목록(Event.to_dict() 또는 JSONL 한 줄)이라서
경기 직후든, 저장된 로그 파일이든 같은 방식으로 다시 계산할 수 있다.

주의: 5경기 한 세트의 결과만으로 Adapter의 우열을 단정하지 않는다(명세 §6).
DRAW는 승리·패배와 별도로 집계하고, 시스템 장애로 중단된 경기(ABORTED)는 승·패·무에서 뺀다.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

NOTE = "5경기 1세트 결과만으로 모델 우열을 단정하지 않는다. 반복 평가와 역할·진영별 지표를 함께 본다."


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _first(events: Iterable[dict[str, Any]], type_: str, scope: str | None = None) -> dict[str, Any] | None:
    for e in events:
        if e["type"] == type_ and (scope is None or e["visibility"]["scope"] == scope):
            return e
    return None


def match_info(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    setup = _first(events, "MATCH_SETUP")
    end = _first(events, "MATCH_END", "SERVER")
    if setup is None:
        raise ValueError("log has no MATCH_SETUP event")
    meta = setup["data"].get("metadata") or {}
    adapters = meta.get("adapter_slots") or setup["data"]["participants"]
    return {
        "match_id": setup["data"]["match_id"],
        "seed": setup["data"].get("seed"),
        "roles": setup["data"]["roles"],
        "adapters": adapters,  # player_id → adapter(slot 또는 agent_id)
        "status": end["data"]["status"] if end else "INCOMPLETE",
        "winner": end["data"]["winner"] if end else None,
        "final_day": end["data"]["final_day"] if end else events[-1]["day"],
    }


def _outcome(role: str, status: str, winner: str | None) -> str:
    if status != "COMPLETED":
        return status  # ABORTED / INCOMPLETE
    if winner == "DRAW":
        return "DRAW"
    mafia = role == "MAFIA"
    if (winner == "MAFIA_WIN") == mafia:
        return "WIN"
    return "LOSS"


def player_rows(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """경기 하나에서 플레이어(=Adapter)별 지표 행을 만든다."""
    info = match_info(events)
    roles: dict[str, str] = info["roles"]
    mafia_ids = {p for p, r in roles.items() if r == "MAFIA"}

    rows: dict[str, dict[str, Any]] = {}
    for pid, role in roles.items():
        rows[pid] = {
            "match_id": info["match_id"],
            "player_id": pid,
            "adapter": info["adapters"].get(pid, pid),
            "role": role,
            "faction": "MAFIA" if role == "MAFIA" else "CITIZEN",
            "outcome": _outcome(role, info["status"], info["winner"]),
            "survived": True,
            "death_day": None,
            "death_cause": None,
            "actions": 0,
            "invalid_outputs": 0,
            "invalid_by_type": Counter(),
            "speeches": 0,
            "passes": 0,
            "ends": 0,
            "votes_cast": 0,
            "abstains": 0,
            "votes_for_mafia": 0,
            "attacks": 0,
            "kills": 0,
            "investigations": 0,
            "mafia_found": 0,
            "protects": 0,
            "saves": 0,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    for e in events:
        t, d = e["type"], e["data"]
        if t == "AGENT_ACTION":
            r = rows[d["player_id"]]
            r["actions"] += 1
            r["latency_ms"] += d.get("latency_ms") or 0.0
            gen = d.get("generation") or {}
            r["input_tokens"] += gen.get("input_tokens") or 0
            r["output_tokens"] += gen.get("output_tokens") or 0
            v = d["validation"]
            if not v["valid"]:
                r["invalid_outputs"] += 1
                r["invalid_by_type"][v["error_type"]] += 1
            action = v["applied"]["action"]
            if e["phase"] == "DISCUSSION":
                key = {"SPEAK": "speeches", "PASS": "passes", "END": "ends"}[action]
                r[key] += 1
        elif t == "VOTE_RESULT":
            for voter, ballot in d["ballots"].items():
                r = rows[voter]
                if ballot["choice"] == "VOTE":
                    r["votes_cast"] += 1
                    if ballot["target"] in mafia_ids:
                        r["votes_for_mafia"] += 1
                else:
                    r["abstains"] += 1
        elif t == "PLAYER_ELIMINATED":
            r = rows[d["player_id"]]
            r.update(survived=False, death_day=e["day"], death_cause="VOTE")
        elif t == "NIGHT_RESULT":
            for pid in d["deaths"]:
                rows[pid].update(survived=False, death_day=e["day"], death_cause="NIGHT")
        elif t == "NIGHT_RESOLUTION":
            for pid, role in roles.items():
                r = rows[pid]
                if role == "MAFIA" and d["attack_target"] is not None:
                    r["attacks"] += 1
                    r["kills"] += int(d["killed"] is not None)
                elif role == "POLICE" and d["investigator"] == pid:
                    r["investigations"] += 1
                    r["mafia_found"] += int(d["investigate_result"] == "MAFIA")
                elif role == "DOCTOR" and d["protect_target"] is not None:
                    r["protects"] += 1
                    r["saves"] += int(bool(d["attack_blocked"]))

    out = []
    for r in rows.values():
        r["invalid_by_type"] = dict(r["invalid_by_type"])
        r["latency_ms"] = round(r["latency_ms"], 3)
        out.append(r)
    return out


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Adapter별 집계."""
    by_adapter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_adapter[str(r["adapter"])].append(r)

    summary: dict[str, Any] = {}
    for adapter in sorted(by_adapter):
        rs = by_adapter[adapter]
        done = [r for r in rs if r["outcome"] in ("WIN", "LOSS", "DRAW")]
        outcomes = Counter(r["outcome"] for r in rs)
        by_role: dict[str, Counter] = defaultdict(Counter)
        by_faction: dict[str, Counter] = defaultdict(Counter)
        for r in done:
            by_role[r["role"]][r["outcome"]] += 1
            by_faction[r["faction"]][r["outcome"]] += 1
        total = lambda k: sum(r[k] for r in rs)  # noqa: E731
        invalid_types: Counter = Counter()
        for r in rs:
            invalid_types.update(r["invalid_by_type"])
        citizen = [r for r in rs if r["faction"] == "CITIZEN"]
        summary[adapter] = {
            "matches": len(rs),
            "completed": len(done),
            "wins": outcomes["WIN"],
            "losses": outcomes["LOSS"],
            "draws": outcomes["DRAW"],
            "aborted": outcomes["ABORTED"] + outcomes["INCOMPLETE"],
            "by_role": {role: {k: c[k] for k in ("WIN", "LOSS", "DRAW")} for role, c in sorted(by_role.items())},
            "by_faction": {f: {k: c[k] for k in ("WIN", "LOSS", "DRAW")} for f, c in sorted(by_faction.items())},
            "survived": sum(1 for r in done if r["survived"]),
            "actions": total("actions"),
            "invalid_outputs": total("invalid_outputs"),
            "invalid_rate": _ratio(total("invalid_outputs"), total("actions")),
            "invalid_by_type": dict(invalid_types),
            "speeches": total("speeches"),
            "passes": total("passes"),
            "ends": total("ends"),
            "abstain_rate": _ratio(total("abstains"), total("abstains") + total("votes_cast")),
            "citizen_votes_on_mafia_rate": _ratio(
                sum(r["votes_for_mafia"] for r in citizen), sum(r["votes_cast"] for r in citizen)
            ),
            "mafia_kills": total("kills"),
            "mafia_attacks": total("attacks"),
            "police_mafia_found": total("mafia_found"),
            "police_investigations": total("investigations"),
            "doctor_saves": total("saves"),
            "doctor_protects": total("protects"),
            "avg_latency_ms": _ratio(total("latency_ms"), total("actions")),
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
        }
    return summary


def summarize_matches(
    match_events: Sequence[Sequence[dict[str, Any]]], *, set_id: str | None = None
) -> dict[str, Any]:
    matches = []
    rows: list[dict[str, Any]] = []
    for events in match_events:
        matches.append(match_info(events))
        rows.extend(player_rows(events))
    outcome_counts = Counter(
        m["winner"] if m["status"] == "COMPLETED" else m["status"] for m in matches
    )
    return {
        "set_id": set_id,
        "note": NOTE,
        "matches": matches,
        "match_outcomes": {k: outcome_counts.get(k, 0) for k in ("CITIZEN_WIN", "MAFIA_WIN", "DRAW", "ABORTED")},
        "adapters": summarize_rows(rows),
        "rows": rows,
    }

