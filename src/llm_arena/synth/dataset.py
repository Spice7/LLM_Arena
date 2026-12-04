"""성향별 SFT 데이터셋 생성.

1. SynthAgent 5명(성향 무작위)으로 엔진 경기를 돌린다.
2. 각 행동 기회의 (Observation, 출력) 중 마피아·일반 시민의 것만 후보로 모은다.
   경찰·의사 예시는 넣지 않는다(명세 §5: 능력 규칙 이해는 추론 시 평가).
3. 성향별로 구성비(토론 발언 / 토론 PASS·END / 투표 / 마피아 밤 공격)를 맞춰 채운다.
4. 학습/검증은 '경기 단위'로 나눈다(같은 경기의 예시가 양쪽에 섞이지 않게).
5. 입력은 실제 경기와 똑같이 prompt.build_messages(observation)로 만든다.

출력: <out>/<style>/train.jsonl, val.jsonl, <out>/manifest.json, <out>/preview.txt
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..engine import run_match
from ..prompt import PROMPT_VERSION, build_messages
from ..rules import PLAYER_IDS
from ..validator import context_from_observation, validate
from .agent import STYLES, STYLE_KO, SynthAgent

GENERATOR_VERSION = "synth-v2"
TRAIN_ROLES = ("MAFIA", "CITIZEN")

MAX_SAME_MESSAGE = 3  # 같은 발언 문장은 성향당 최대 3번까지만 넣는다(반복 학습 방지)

# 구성비(권장안): 토론 60%(그중 발언 85%, PASS·END 15%), 투표 25%, 마피아 밤 공격 15%
MIX = {"speak": 0.60 * 0.85, "silent": 0.60 * 0.15, "vote": 0.25, "night": 0.15}


@dataclass
class Example:
    style: str
    split: str
    category: str
    match_id: str
    observation: dict[str, Any]
    output: str

    def to_record(self) -> dict[str, Any]:
        messages = build_messages(self.observation)
        obs = self.observation
        action = json.loads(self.output)["action"]
        return {
            "messages": messages + [{"role": "assistant", "content": self.output}],
            "meta": {
                "style": self.style,
                "category": self.category,
                "action": action,
                "match_id": self.match_id,
                "day": obs["day"],
                "phase": obs["phase"],
                "role": obs["self"]["role"],
                "player_id": obs["self"]["player_id"],
                "prompt_version": PROMPT_VERSION,
                "generator": GENERATOR_VERSION,
            },
        }


def category_of(observation: dict[str, Any], output: str) -> str:
    phase = observation["phase"]
    if phase == "DISCUSSION":
        return "speak" if json.loads(output)["action"] == "SPEAK" else "silent"
    return "vote" if phase == "VOTE" else "night"


def quotas(total: int) -> dict[str, int]:
    q = {k: int(math.floor(total * v)) for k, v in MIX.items()}
    q["speak"] += total - sum(q.values())  # 반올림 차이는 발언에 몰아준다
    return q


@dataclass
class BuildResult:
    examples: dict[str, list[Example]] = field(default_factory=lambda: defaultdict(list))
    games: int = 0
    winners: Counter = field(default_factory=Counter)
    citizen_votes: int = 0
    citizen_votes_on_mafia: int = 0
    real_added: dict = field(default_factory=dict)
    real_stats: dict = field(default_factory=dict)


def build(per_style: int = 600, val_ratio: float = 0.1, seed: int = 0, keep_prob: float = 0.35,
          max_games: int = 20000, later_day_keep: float = 0.9, wrong_vote_keep: float = 0.4) -> BuildResult:
    """v2 추가 옵션
    later_day_keep: 2일차 이후 예시의 채택 확률. 근거가 쌓인 상황의 판단을 더 많이 배우게 한다.
    wrong_vote_keep: 2일차 이후 시민이 마피아가 아닌 사람에게 던진 표를 남길 확률(필터링된 모방학습).
                     표 자체는 공개 근거로만 정해지므로, 맞힌 판단의 비중을 높이는 효과만 있다."""
    rng = random.Random(seed)
    n_val = int(round(per_style * val_ratio))
    targets = {"train": quotas(per_style - n_val), "val": quotas(n_val)}
    need = {(st, sp, cat): n for st in STYLES for sp, q in targets.items() for cat, n in q.items()}
    result = BuildResult()
    val_every = max(2, int(round(1 / val_ratio))) if val_ratio > 0 else 0
    used_messages: dict[str, Counter] = defaultdict(Counter)

    g = 0
    while any(v > 0 for v in need.values()):
        if g >= max_games:
            short = {k: v for k, v in need.items() if v > 0}
            raise RuntimeError(f"could not fill quotas within {max_games} games: {short}")
        split = "val" if val_every and g % val_every == 0 else "train"
        styles = {pid: rng.choice(STYLES) for pid in PLAYER_IDS}
        agents = {pid: SynthAgent(f"synth-{styles[pid]}", styles[pid], seed=seed * 1_000_003 + g * 10 + i)
                  for i, pid in enumerate(PLAYER_IDS)}
        match_id = f"synth-{seed}-{g:05d}"
        res = run_match(match_id, agents, seed=seed * 1_000_003 + g)
        result.games += 1
        result.winners[res.winner.value if res.winner else res.status.value] += 1
        roles = {p: r.value for p, r in res.roles.items()}
        mafia = next(p for p, r in roles.items() if r == "MAFIA")

        for pid, agent in agents.items():
            for obs, out in agent.records:
                if obs["phase"] == "VOTE" and roles[pid] == "CITIZEN":
                    parsed = json.loads(out)
                    if parsed["action"] == "VOTE":
                        result.citizen_votes += 1
                        result.citizen_votes_on_mafia += int(parsed["target"] == mafia)
                if roles[pid] not in TRAIN_ROLES:
                    continue
                cat = category_of(obs, out)
                key = (agent.style, split, cat)
                kp = keep_prob if obs["day"] <= 1 else max(keep_prob, later_day_keep)
                if need.get(key, 0) <= 0 or rng.random() > kp:
                    continue
                if cat == "vote" and roles[pid] == "CITIZEN" and obs["day"] >= 2:
                    parsed = json.loads(out)
                    if parsed.get("target") != mafia and rng.random() > wrong_vote_keep:
                        continue
                v = validate(out, context_from_observation(obs))
                if not v.valid:  # 생성기 버그 방지: 규칙 위반 라벨은 절대 넣지 않는다
                    raise AssertionError(f"invalid synthetic label {out!r}: {v.error_type}")
                if v.applied.message is not None:
                    if used_messages[agent.style][v.applied.message] >= MAX_SAME_MESSAGE:
                        continue
                    used_messages[agent.style][v.applied.message] += 1
                result.examples[agent.style].append(Example(agent.style, split, cat, match_id, obs, out))
                need[key] -= 1
        g += 1
    return result


def add_real_speeches(result: BuildResult, turns: list, *, per_style: int, seed: int = 0) -> dict[str, int]:
    """재생한 실제 경기 발언(필터 통과분)을 성향별 학습 세트에 겹치지 않게 나눠 넣는다(검증 세트는 합성만)."""
    rng = random.Random(seed + 7)
    pool = list(turns)
    rng.shuffle(pool)
    added: dict[str, int] = {}
    for i, style in enumerate(STYLES):
        chunk = pool[i::len(STYLES)][:per_style]  # 통과분이 적어도 성향별로 고르게(겹치지 않게) 나눈다
        for t in chunk:
            out = json.dumps({"action": "SPEAK", "message": t.applied["message"].strip()},
                             ensure_ascii=False, separators=(",", ":"))
            v = validate(out, context_from_observation(t.observation))
            if not v.valid:
                continue
            result.examples[style].append(Example(style, "train", "speak_real", t.match_id, t.observation, out))
        added[style] = len(chunk)
    result.real_added = added
    return added


def write(result: BuildResult, out_dir: str | Path, *, per_style: int, val_ratio: float, seed: int) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generator": GENERATOR_VERSION,
        "prompt_version": PROMPT_VERSION,
        "seed": seed,
        "per_style": per_style,
        "val_ratio": val_ratio,
        "train_roles": list(TRAIN_ROLES),
        "mix": MIX,
        "options": {"later_day_keep": 0.9, "wrong_vote_keep": 0.4},
        "max_same_message": MAX_SAME_MESSAGE,
        "games_simulated": result.games,
        "game_outcomes": dict(result.winners),
        "citizen_votes_on_mafia_rate": round(result.citizen_votes_on_mafia / result.citizen_votes, 4)
        if result.citizen_votes else None,
        "real_speeches_added": result.real_added,
        "real_speech_stats": result.real_stats,
        "styles": {},
        "note": "엔진 기반 합성 데이터. 근거 문장은 Observation의 실제 기록만 인용한다. "
                "경찰·의사 예시는 제외(명세 §5).",
    }
    preview_lines: list[str] = []
    for style in STYLES:
        exs = result.examples[style]
        sdir = out / style
        sdir.mkdir(exist_ok=True)
        stats: dict[str, Any] = {"name_ko": STYLE_KO[style]}
        for split in ("train", "val"):
            rows = [e for e in exs if e.split == split]
            with (sdir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                for e in rows:
                    f.write(json.dumps(e.to_record(), ensure_ascii=False) + "\n")
            speeches = [json.loads(e.output).get("message", "") for e in rows if e.category == "speak"]
            stats[split] = {
                "examples": len(rows),
                "by_category": dict(Counter(e.category for e in rows)),
                "by_role": dict(Counter(e.observation["self"]["role"] for e in rows)),
                "by_day": dict(sorted(Counter(e.observation["day"] for e in rows).items())),
                "actions": dict(Counter(json.loads(e.output)["action"] for e in rows)),
                "matches": len({e.match_id for e in rows}),
                "avg_message_chars": round(sum(map(len, speeches)) / len(speeches), 1) if speeches else None,
                "unique_messages": len(set(speeches)),
            }
        manifest["styles"][style] = stats

        preview_lines.append(f"===== {style} ({STYLE_KO[style]}) =====")
        sample = [e for e in exs if e.split == "train"]
        prng = random.Random(seed + len(style))
        for e in prng.sample(sample, min(8, len(sample))):
            o = e.observation
            preview_lines.append(f"[{o['self']['role']} {o['self']['player_id']} · {o['day']}일차 {o['phase']}] {e.output}")
        preview_lines.append("")

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "preview.txt").write_text("\n".join(preview_lines), encoding="utf-8")
    return manifest
