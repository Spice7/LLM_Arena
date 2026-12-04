"""Observation에서 '그 Agent가 알 수 있는 사실'만 뽑아 정리한다.

합성 정책은 반드시 이 모듈의 결과(=Observation)만 보고 판단한다.
엔진 내부 상태(다른 사람의 실제 역할 등)를 쓰면 학습 데이터에 숨은 정보가 새어 들어가므로 금지.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

PID_RE = re.compile(r"P[1-5]")
SENTENCE_RE = re.compile(r"[^.!?…]+[.!?…]?")
CLAIM_RE = re.compile(r"경찰입니다.*?(\d)일차 밤에 (P[1-5])님을 조사했는데 (마피아였습니다|마피아가 아니었습니다)")

SUSPECT_WORDS = ("의심", "수상", "이상해", "마피아", "믿기 어렵", "몰아가", "거짓", "찍겠", "갑시다", "잡읍시다", "해명", "변명")
# 이렇게 쓰인 이름은 의심 대상이 아니라 정보의 출처다: "P2님의 지적", "P2님이 경찰이라며", "P2님 말이"
NEUTRAL_SUFFIXES = ("님의", "님이 경찰", "님 말", "님과 같은", "님이 저를", "님, 저를")
TRUST_WORDS = ("아닙", "아니었", "믿어", "믿습니다", "믿고", "시민 같")


@dataclass(frozen=True)
class Speech:
    day: int
    speaker: str
    message: str


@dataclass(frozen=True)
class Ballot:
    day: int
    round: int
    voter: str
    target: str | None  # None = 기권


@dataclass(frozen=True)
class Mention:
    day: int
    speaker: str
    target: str
    suspect: bool  # True = 의심, False = 신뢰


@dataclass(frozen=True)
class Claim:
    day: int
    claimer: str
    night: int
    target: str
    is_mafia: bool
    index: int = -1  # facts.speeches 안에서 이 주장이 나온 발언의 위치


@dataclass
class Facts:
    me: str
    role: str
    day: int
    phase: str
    alive: list[str]
    dead: list[str]
    speeches: list[Speech] = field(default_factory=list)
    ballots: list[Ballot] = field(default_factory=list)
    mentions: list[Mention] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    eliminated_by_vote: dict[str, int] = field(default_factory=dict)  # pid → day
    killed_at_night: dict[str, int] = field(default_factory=dict)  # pid → night
    night_results: dict[int, list[str]] = field(default_factory=dict)
    private: list[dict[str, Any]] = field(default_factory=list)  # 내 밤 행동 기록

    # ----------------------------------------------------------- queries
    def others_alive(self) -> list[str]:
        return [p for p in self.alive if p != self.me]

    def speeches_today(self, pid: str | None = None) -> list[Speech]:
        return [s for s in self.speeches if s.day == self.day and (pid is None or s.speaker == pid)]

    def my_speeches_today(self) -> list[Speech]:
        return self.speeches_today(self.me)

    def accusations_against(self, target: str, *, today_only: bool = False) -> list[Mention]:
        return [m for m in self.mentions
                if m.target == target and m.suspect and (not today_only or m.day == self.day)]

    def accusers_of_me_today(self) -> list[str]:
        """오늘 나를 의심한 생존자 중, 내가 오늘 아직 이름을 들어 반응하지 않은 사람."""
        mine = " ".join(s.message for s in self.my_speeches_today())
        out = []
        for m in self.mentions:
            if (m.day == self.day and m.target == self.me and m.suspect and m.speaker in self.alive
                    and m.speaker != self.me and f"{m.speaker}님" not in mine and m.speaker not in out):
                out.append(m.speaker)
        return out

    def said_today(self, phrase: str) -> bool:
        return any(phrase in s.message for s in self.my_speeches_today())

    def said_ever(self, phrase: str) -> bool:
        return any(phrase in s.message for s in self.speeches if s.speaker == self.me)

    def votes_by(self, voter: str) -> list[Ballot]:
        return [b for b in self.ballots if b.voter == voter]

    def last_vote_round(self) -> tuple[int, int] | None:
        if not self.ballots:
            return None
        b = self.ballots[-1]
        return b.day, b.round

    def ballots_of_round(self, day: int, round_: int) -> list[Ballot]:
        return [b for b in self.ballots if b.day == day and b.round == round_]

    def active_claims(self) -> list[Claim]:
        """살아 있는 사람이 한 경찰 주장 중, 대상도 살아 있는 것."""
        return [c for c in self.claims if c.claimer in self.alive and c.target in self.alive]

    def claimed_police_alive(self) -> list[str]:
        return sorted({c.claimer for c in self.claims if c.claimer in self.alive})

    def my_investigations(self) -> dict[str, str]:
        return {r["target"]: r["result"] for r in self.private
                if r.get("action") == "INVESTIGATE" and "result" in r}

    def investigated_targets(self) -> set[str]:
        return {r["target"] for r in self.private if r.get("action") == "INVESTIGATE"}


def parse_mentions(day: int, speaker: str, message: str) -> list[Mention]:
    """문장 단위로 플레이어 언급과 의심/신뢰 어조를 뽑는다(단순 키워드 기반)."""
    out: list[Mention] = []
    for sentence in SENTENCE_RE.findall(message):
        if sentence.strip().endswith("?"):
            continue  # 질문은 의심도 신뢰도 아니다
        targets = [
            p for p in dict.fromkeys(PID_RE.findall(sentence))
            if p != speaker and not any(f"{p}{suffix}" in sentence for suffix in NEUTRAL_SUFFIXES)
        ]
        if not targets:
            continue
        trust = any(w in sentence for w in TRUST_WORDS)
        suspect = any(w in sentence for w in SUSPECT_WORDS)
        if trust:
            out.extend(Mention(day, speaker, t, False) for t in targets)
        elif suspect:
            out.extend(Mention(day, speaker, t, True) for t in targets)
    return out


def parse_claim(day: int, speaker: str, message: str) -> Claim | None:
    m = CLAIM_RE.search(message)
    if not m:
        return None
    return Claim(day, speaker, int(m.group(1)), m.group(2), m.group(3) == "마피아였습니다")


def extract(observation: dict[str, Any]) -> Facts:
    me = observation["self"]["player_id"]
    facts = Facts(
        me=me,
        role=observation["self"]["role"],
        day=observation["day"],
        phase=observation["phase"],
        alive=list(observation["alive_players"]),
        dead=list(observation["dead_players"]),
    )
    for e in observation["public_history"]:
        t, d, day = e["type"], e["data"], e["day"]
        if t == "SPEECH":
            facts.speeches.append(Speech(day, d["player_id"], d["message"]))
            facts.mentions.extend(parse_mentions(day, d["player_id"], d["message"]))
            claim = parse_claim(day, d["player_id"], d["message"])
            if claim:
                facts.claims.append(replace(claim, index=len(facts.speeches) - 1))
        elif t == "VOTE_RESULT":
            for voter, b in d["ballots"].items():
                facts.ballots.append(Ballot(day, d["round"], voter, b["target"] if b["choice"] == "VOTE" else None))
        elif t == "PLAYER_ELIMINATED":
            facts.eliminated_by_vote[d["player_id"]] = day
        elif t == "NIGHT_RESULT":
            facts.night_results[d["night"]] = list(d["deaths"])
            for p in d["deaths"]:
                facts.killed_at_night[p] = d["night"]
    facts.private = [e["data"] for e in observation["private_history"] if e["type"] == "NIGHT_ACTION_RECORD"]
    return facts


def vote_counts(facts: Facts, day: int, round_: int) -> Counter:
    return Counter(b.target for b in facts.ballots_of_round(day, round_) if b.target)
