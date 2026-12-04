"""성향별 합성 Agent — Observation만 보고 행동과 발언을 정하는 규칙 기반 정책.

성향(STYLES)
- logical    논리·분석형: 기록을 근거로 차분히 지목, 발언 빈도 보통
- aggressive 공격·주도형: 단정적으로 몰아가고 투표를 주도, 발언 많음, 기권 거의 없음
- cautious   신중·관망형: 단정 피하고 질문 위주, PASS 많음, 불확실하면 기권
- social     사교·설득형: 공감·합의 유도, 다른 사람 의견에 동조, 다수 쪽 투표

정보 경계: 판단 재료는 facts.extract(observation)뿐이다. 마피아는 자신이 마피아라는 것,
경찰은 자신의 조사 결과만 추가로 안다(둘 다 Observation에 있는 정보).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

from ..agents import Agent
from ..rules import MAX_MESSAGE_LENGTH
from . import phrases as P
from .facts import Facts, extract, vote_counts

STYLES: tuple[str, ...] = ("logical", "aggressive", "cautious", "social")
STYLE_KO = {"logical": "논리·분석형", "aggressive": "공격·주도형", "cautious": "신중·관망형", "social": "사교·설득형"}


@dataclass(frozen=True)
class StyleParams:
    speak: float  # 그날 첫 차례에서 발언할 확률
    decay: float  # 발언할 때마다 다음 발언 확률에 곱하는 값
    end_ratio: float  # 발언하지 않을 때 PASS 대신 END를 고를 비율
    abstain: float  # 투표 기권 기본 확률
    noise: float  # 의심 점수 흔들림
    claim: float  # (경찰일 때) 마피아를 찾으면 공개할 확률
    intents: dict[str, float]


PARAMS: dict[str, StyleParams] = {
    "logical": StyleParams(0.75, 0.75, 0.25, 0.05, 0.3, 0.7,
                           {"accuse": 0.5, "question": 0.2, "agree": 0.15, "plan": 0.15}),
    "aggressive": StyleParams(0.9, 0.85, 0.15, 0.0, 0.5, 0.95,
                              {"accuse": 0.7, "question": 0.1, "agree": 0.1, "plan": 0.1}),
    "cautious": StyleParams(0.5, 0.6, 0.35, 0.25, 0.3, 0.35,
                            {"accuse": 0.3, "question": 0.4, "agree": 0.2, "plan": 0.1}),
    "social": StyleParams(0.8, 0.75, 0.2, 0.05, 0.4, 0.6,
                          {"accuse": 0.35, "question": 0.15, "agree": 0.3, "plan": 0.2}),
}


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class SynthAgent(Agent):
    """합성 데이터용 Agent. act()가 받은 Observation과 낸 출력을 records에 남긴다."""

    def __init__(self, agent_id: str, style: str, seed: int | None = None):
        if style not in PARAMS:
            raise ValueError(f"unknown style {style!r}")
        super().__init__(agent_id)
        self.style = style
        self.p = PARAMS[style]
        self.rng = random.Random(seed)
        self.records: list[tuple[dict[str, Any], str]] = []

    def begin_match(self, match_id: str, player_id: str) -> None:
        self.records = []

    def act(self, observation: dict[str, Any]) -> str:
        facts = extract(observation)
        phase = observation["phase"]
        if phase == "DISCUSSION":
            out = self._discussion(facts, observation)
        elif phase == "VOTE":
            out = self._vote(facts, observation)
        else:
            out = self._night(facts, observation)
        self.records.append((observation, out))
        return out

    # ------------------------------------------------------------ scoring
    def suspicion(self, facts: Facts, *, as_citizen: bool = True) -> dict[str, float]:
        """공개 정보 기반 의심 점수(시민 관점). 마피아도 '남들이 누구를 의심할지' 가늠할 때 쓴다."""
        me = facts.me
        score = {p: 0.0 for p in facts.others_alive()}
        for m in facts.mentions:
            w = 1.0 if m.day == facts.day else 0.6
            if m.target in score:
                score[m.target] += w if m.suspect else -0.5 * w
            if as_citizen and m.target == me and m.suspect and m.speaker in score:
                score[m.speaker] += 1.2 * w  # 시민인 나를 의심하는 사람은 수상하다
        for b in facts.ballots:
            if b.target in score:
                score[b.target] += 0.3
            if as_citizen and b.target == me and b.voter in score:
                score[b.voter] += 0.8
        for c in facts.claims:
            if c.claimer not in facts.alive:
                continue
            if c.target == me and c.is_mafia and as_citizen and c.claimer in score:
                score[c.claimer] += 5.0  # 시민인 나를 마피아라 한 '경찰'은 거짓
            elif c.target in score:
                score[c.target] += 4.0 if c.is_mafia else -2.0
        if facts.role == "POLICE":
            for target, result in facts.my_investigations().items():
                if target in score:
                    score[target] += 10.0 if result == "MAFIA" else -5.0
        # v2: 밤에 살해된 사람은 마피아에게 위협이었다 → 그가 의심하고 투표한 사람이 수상하다
        for dead in facts.killed_at_night:
            for m in facts.mentions:
                if m.speaker == dead and m.suspect and m.target in score:
                    score[m.target] += 3.0
            for b in facts.ballots:
                if b.voter == dead and b.target in score:
                    score[b.target] += 2.0
        # v2: 근거가 쌓이는 2일차부터는 인상(노이즈)보다 근거를 더 따른다
        noise = self.p.noise * (0.5 if facts.day >= 2 else 1.0)
        for p in score:
            score[p] += self.rng.gauss(0.0, noise)
        return score

    def threat(self, facts: Facts) -> dict[str, float]:
        """마피아 관점: 나를 위협하는 정도."""
        me = facts.me
        score = {p: 0.0 for p in facts.others_alive()}
        for m in facts.mentions:
            if m.target == me and m.suspect and m.speaker in score:
                score[m.speaker] += 1.0
        for b in facts.ballots:
            if b.target == me and b.voter in score:
                score[b.voter] += 1.0
        for c in facts.claims:
            if c.claimer in score:
                score[c.claimer] += 6.0 if c.target == me else 3.0
        for p in score:
            score[p] += self.rng.gauss(0.0, self.p.noise)
        return score

    @staticmethod
    def _top(score: dict[str, float], pool: list[str] | None = None) -> list[str]:
        items = [(p, s) for p, s in score.items() if pool is None or p in pool]
        return [p for p, _ in sorted(items, key=lambda x: (-x[1], x[0]))]

    def _scapegoat(self, facts: Facts, pool: list[str]) -> str:
        """마피아가 몰아갈 시민: 이미 의심받는 사람에 묻어가거나(사교·신중), 위협을 제거(공격)."""
        public = self._top(self.suspicion(facts, as_citizen=False), pool)
        threats = self._top(self.threat(facts), pool)
        if self.style == "aggressive" and threats and self.rng.random() < 0.6:
            return threats[0]
        if self.style == "logical" and threats and self.rng.random() < 0.4:
            return threats[0]
        return public[0] if public else self.rng.choice(pool)

    # ---------------------------------------------------------- discussion
    def _discussion(self, facts: Facts, obs: dict[str, Any]) -> str:
        spoke = len(facts.my_speeches_today())
        accused = facts.accusers_of_me_today()
        new_claim = self._unreacted_claim(facts)
        prob = self.p.speak * (self.p.decay ** spoke)
        if accused or new_claim:
            prob = max(prob, 0.95)
        if obs["phase_context"].get("remaining_speeches", 0) <= 0 or self.rng.random() >= prob:
            return self._silent(spoke)
        said = {s.message for s in facts.speeches_today(facts.me)}
        for _ in range(4):  # 오늘 이미 한 말과 똑같은 발언은 피한다
            message = self._compose(facts, accused, new_claim)
            if message not in said:
                return _dump({"action": "SPEAK", "message": message})
        return self._silent(spoke)

    def _silent(self, spoke: int) -> str:
        end = self.rng.random() < self.p.end_ratio * (1.5 if spoke >= 2 else 1.0)
        return _dump({"action": "END" if end else "PASS"})

    def _unreacted_claim(self, facts: Facts):
        """아직 내가 반응하지 않은(그 뒤로 내가 발언하지 않은) 마피아 지목 경찰 주장."""
        for c in reversed(facts.active_claims()):
            if c.claimer == facts.me or not c.is_mafia:
                continue
            if not any(i > c.index and s.speaker == facts.me for i, s in enumerate(facts.speeches)):
                return c
        return None

    def _compose(self, facts: Facts, accused: list[str], claim) -> str:
        st, rng = self.style, self.rng
        parts: list[str] = []
        first_today = not facts.my_speeches_today()
        others = facts.others_alive()

        if first_today and facts.day >= 2:
            deaths = facts.night_results.get(facts.day - 1)
            if deaths is not None and rng.random() < 0.7:
                if deaths:
                    parts.append(rng.choice(P.NIGHT_DEATH[st]).format(x=P.N(deaths[0])))
                else:
                    parts.append(rng.choice(P.NIGHT_NONE[st]))

        if facts.role == "POLICE":
            claim_text = self._police_claim(facts)
            if claim_text:
                parts.append(claim_text)
                return self._fit(parts)

        mafia = facts.role == "MAFIA"
        if claim is not None:
            c, t = P.N(claim.claimer), P.N(claim.target)
            if claim.target == facts.me:
                table = P.COUNTER_CLAIM if mafia else P.FALSE_CLAIM_ON_ME
                parts.append(rng.choice(table[st]).format(c=c))
                return self._fit(parts)
            if not mafia or rng.random() < 0.5:  # 마피아는 시민 행세로 동조하기도 한다
                parts.append(rng.choice(P.REACT_CLAIM[st]).format(c=c, t=t))
                return self._fit(parts)

        said_citizen = facts.said_today("시민입니다") or facts.said_today("시민이에요") or facts.said_today("시민이니까")
        claim_citizen = rng.choice(P.CLAIM_CITIZEN[st])
        if accused:
            parts.append(rng.choice(P.DEFEND[st]).format(a=P.N(accused[0])))
            if mafia and rng.random() < 0.4 and not said_citizen:
                parts.append(claim_citizen)
                said_citizen = True
            if rng.random() < 0.5:
                return self._fit(parts)

        nothing_happened = facts.day == 1 and not facts.speeches_today() and not facts.ballots
        if nothing_happened:
            parts.append(rng.choice(P.OPEN_DAY1[st]).format(t=P.N(rng.choice(others))))
            return self._fit(parts)

        if mafia:
            target = self._scapegoat(facts, others)
        else:
            ranked = self._top(self.suspicion(facts), others)
            target = ranked[0]
        intent = rng.choices(list(self.p.intents), weights=list(self.p.intents.values()))[0]
        text = self._intent_text(facts, intent, target)
        parts.append(text)
        if mafia and rng.random() < 0.25 and not said_citizen:
            parts.append(claim_citizen)
        closer = rng.choice(P.CLOSERS[st])
        if closer:
            parts.append(closer)
        return self._fit(parts)

    def _intent_text(self, facts: Facts, intent: str, target: str) -> str:
        st, rng, t = self.style, self.rng, P.N(target)
        if intent == "agree":
            supporters = sorted({m.speaker for m in facts.accusations_against(target)
                                 if m.speaker != facts.me and m.speaker in facts.alive})
            if supporters:
                return rng.choice(P.AGREE[st]).format(a=P.N(rng.choice(supporters)), t=t)
            intent = "accuse"
        if intent == "plan":
            ranked = self._top(self.suspicion(facts, as_citizen=facts.role != "MAFIA"), facts.others_alive())
            second = [p for p in ranked if p != target]
            if second and (facts.ballots or facts.mentions):
                return rng.choice(P.PLAN_VOTE[st]).format(t=t, u=P.N(second[0]))
            intent = "accuse"
        if intent == "question":
            q = P.question_for(facts, target, rng)
            if q is not None:
                return rng.choice(P.QUESTION_WRAP[st]).format(q=q)
        reason = P.pick_reason(facts, target, rng)
        if reason is None:  # 아직 근거가 될 기록이 없다
            return rng.choice(P.SOFT[st]).format(t=t)
        return rng.choice(P.ACCUSE[st]).format(reason=reason.text, t=t)

    def _police_claim(self, facts: Facts) -> str | None:
        if facts.said_ever("경찰입니다"):
            return None
        for target, result in facts.my_investigations().items():
            if result == "MAFIA" and target in facts.alive and self.rng.random() < self.p.claim:
                night = next(r["night"] for r in facts.private if r.get("target") == target and "result" in r)
                return P.POLICE_CLAIM[0].format(n=night, t=P.N(target), result="마피아였습니다.")
        return None

    @staticmethod
    def _fit(parts: list[str]) -> str:
        parts = [p for p in parts if p]
        text = " ".join(parts)
        while len(text) > MAX_MESSAGE_LENGTH and len(parts) > 1:
            parts.pop()  # 뒤쪽(맺음말 등)부터 뺀다
            text = " ".join(parts)
        return text[:MAX_MESSAGE_LENGTH]

    # ---------------------------------------------------------------- vote
    def _vote(self, facts: Facts, obs: dict[str, Any]) -> str:
        targets = obs["valid_targets"]
        if not targets:
            return _dump({"action": "ABSTAIN"})
        if facts.role == "MAFIA":
            choice = self._scapegoat(facts, targets)
            return _dump({"action": "VOTE", "target": choice})
        score = self.suspicion(facts)
        ranked = self._top(score, targets)
        best = ranked[0]
        # v2: 오늘 내가 발언에서 의심한 사람에게 일관되게 투표한다(더 강한 근거가 생기지 않았다면)
        mine = [m.target for m in facts.mentions
                if m.speaker == facts.me and m.day == facts.day and m.suspect and m.target in targets]
        if mine and score.get(mine[-1], -1e9) >= score[best] - 1.5:
            best = mine[-1]
        uncertain = score[best] < 0.6
        abstain = self.p.abstain * (2.0 if uncertain else 1.0)
        if self.rng.random() < abstain:
            return _dump({"action": "ABSTAIN"})
        if self.style == "social":
            last = facts.last_vote_round()
            if last and last[0] == facts.day:  # 재투표: 1차에서 많이 받은 쪽으로 동조
                counts = vote_counts(facts, *last)
                popular = [p for p, _ in counts.most_common() if p in targets]
                if popular and self.rng.random() < 0.6:
                    best = popular[0]
        return _dump({"action": "VOTE", "target": best})

    # --------------------------------------------------------------- night
    def _night(self, facts: Facts, obs: dict[str, Any]) -> str:
        targets = obs["valid_targets"]
        role = facts.role
        if not targets:
            return _dump({"action": "PASS"})
        if role == "MAFIA":
            police = [p for p in facts.claimed_police_alive() if p in targets]
            if police and self.rng.random() < 0.85:
                return _dump({"action": "ATTACK", "target": police[0]})
            if self.style == "cautious" and self.rng.random() < 0.08:
                return _dump({"action": "PASS"})
            ranked = self._top(self.threat(facts), targets)
            return _dump({"action": "ATTACK", "target": ranked[0]})
        if role == "POLICE":
            done = facts.investigated_targets()
            pool = [p for p in targets if p not in done] or targets
            ranked = self._top(self.suspicion(facts), pool)
            return _dump({"action": "INVESTIGATE", "target": ranked[0]})
        if role == "DOCTOR":
            police = [p for p in facts.claimed_police_alive() if p in targets and p != facts.me]
            if police and self.rng.random() < 0.8:
                return _dump({"action": "PROTECT", "target": police[0]})
            if self.rng.random() < 0.45:
                return _dump({"action": "PROTECT", "target": facts.me})
            score = self.suspicion(facts)
            trusted = sorted((p for p in targets if p != facts.me), key=lambda p: score.get(p, 0.0))
            return _dump({"action": "PROTECT", "target": trusted[0] if trusted else facts.me})
        return _dump({"action": "PASS"})
