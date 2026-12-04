"""Model Runner 최소 검증(PoC) — Base Model 로딩, Adapter 전환, 응답 형식, 시간·메모리 측정.

명세 §7-3: Gemma 4 + PEFT/LoRA 로딩·전환·순차 추론의 최소 PoC.
실제 경기와 같은 프롬프트를 쓰기 위해 Mock 경기에서 페이즈별 대표 Observation을 뽑아 입력한다.
결과는 측정값일 뿐이며, Adapter의 게임 성능을 뜻하지 않는다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .agents import PolicyAgent, RandomMockAgent
from .engine import run_match
from .prompt import build_messages
from .roles import Role
from .rotation import ADAPTER_SLOTS
from .rules import PLAYER_IDS
from .runner import ModelRunner
from .validator import context_from_observation, validate

_SAMPLE_ROLES = {"P1": Role.MAFIA, "P2": Role.POLICE, "P3": Role.DOCTOR, "P4": Role.CITIZEN, "P5": Role.CITIZEN}


def sample_observations(seed: int = 0) -> list[tuple[str, dict[str, Any]]]:
    """Mock 경기에서 대표 상황을 고른다: 1일차 토론, 2일차 이후 토론(이력 김), 투표, 밤(역할별)."""
    for s in range(seed, seed + 50):
        agents = {p: PolicyAgent(p, RandomMockAgent(p, seed=s * 10 + i).act) for i, p in enumerate(PLAYER_IDS)}
        run_match("poc-sample", agents, seed=s, roles=_SAMPLE_ROLES)
        all_obs = [(p, o) for p in PLAYER_IDS for o in agents[p].observations]
        picks: dict[str, dict[str, Any]] = {}
        for pid, o in all_obs:
            role = o["self"]["role"]
            if o["phase"] == "DISCUSSION" and o["day"] == 1:
                picks.setdefault("discussion_day1", o)
            elif o["phase"] == "DISCUSSION" and o["day"] >= 2:
                picks.setdefault("discussion_later", o)
            elif o["phase"] == "VOTE":
                picks.setdefault("vote", o)
            elif o["phase"] == "NIGHT":
                picks.setdefault(f"night_{role.lower()}", o)
        wanted = ["discussion_day1", "discussion_later", "vote", "night_mafia", "night_police", "night_doctor"]
        if all(k in picks for k in wanted):
            return [(k, picks[k]) for k in wanted]
    raise RuntimeError("could not collect sample observations")


def run_poc(runner: ModelRunner, *, include_base: bool = True, repeats: int = 1, log=print) -> dict[str, Any]:
    samples = sample_observations()
    slots: list[str | None] = ([None] if include_base else []) + list(ADAPTER_SLOTS)
    calls = []
    for slot in slots:
        for name, obs in samples:
            for _ in range(repeats):
                messages = build_messages(obs)
                t0 = time.perf_counter()
                result = runner.generate(slot, messages)
                wall = time.perf_counter() - t0
                v = validate(result.text, context_from_observation(obs))
                row = {
                    "adapter": slot or "BASE",
                    "sample": name,
                    "valid": v.valid,
                    "error_type": v.error_type.value if v.error_type else None,
                    "applied": v.applied.to_dict(),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "seconds": round(wall, 3),
                    "output": result.text[:400],
                    **result.extra,
                }
                calls.append(row)
                log(f"[{row['adapter']:>4}] {name:<17} valid={str(v.valid):<5} "
                    f"in={row['input_tokens']} out={row['output_tokens']} {row['seconds']}s "
                    f"{('ERR ' + row['error_type']) if not v.valid else ''}")

    valid = sum(c["valid"] for c in calls)
    seconds = [c["seconds"] for c in calls]
    report = {
        "runner": runner.describe(),
        "load_seconds": getattr(runner, "load_seconds", None),
        "memory": runner.memory_report() if hasattr(runner, "memory_report") else None,
        "calls": calls,
        "summary": {
            "calls": len(calls),
            "valid": valid,
            "valid_rate": round(valid / len(calls), 4) if calls else None,
            "avg_seconds": round(sum(seconds) / len(seconds), 3) if seconds else None,
            "max_seconds": max(seconds) if seconds else None,
            "max_vram_peak_mb": max((c.get("vram_peak_mb") or 0) for c in calls) or None,
        },
    }
    return report


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
