"""Agent 실행 인터페이스와 Mock Agent.

Agent는 Observation(dict)을 받아 원본 텍스트 출력(str)을 돌려준다.
검증은 엔진의 Validator가 하므로 Agent 출력은 틀려도 된다.
모델 서버·GPU 장애처럼 'LLM 출력'이 아닌 실패는 AgentSystemError(또는 다른 예외)로 알린다.
엔진은 이를 형식 오류와 구분해 경기를 중단(ABORTED)한다.
"""

from __future__ import annotations

import json
import random
import time
from abc import ABC, abstractmethod
from typing import Any, Callable


class AgentSystemError(Exception):
    """모델 서버/GPU/런타임 장애. Agent의 전략 실패로 간주하지 않는다."""


class Agent(ABC):
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def begin_match(self, match_id: str, player_id: str) -> None:
        """새 경기 시작. 이전 경기 기억을 넘겨받지 않는다(기본 구현은 아무것도 하지 않음)."""

    @abstractmethod
    def act(self, observation: dict[str, Any]) -> str:
        """Observation에 대한 원본 출력(JSON 텍스트여야 하지만 보장되지 않음)."""


class PolicyAgent(Agent):
    """함수로 행동을 정하는 Agent. 테스트와 시나리오 재현용. 받은 Observation을 모두 기록한다."""

    def __init__(self, agent_id: str, policy: Callable[[dict[str, Any]], str]):
        super().__init__(agent_id)
        self.policy = policy
        self.observations: list[dict[str, Any]] = []

    def begin_match(self, match_id: str, player_id: str) -> None:
        self.observations = []

    def act(self, observation: dict[str, Any]) -> str:
        self.observations.append(observation)
        return self.policy(observation)


_MOCK_LINES = (
    "{t}의 말이 앞뒤가 안 맞는 것 같습니다.",
    "저는 {t}를 아직 믿기 어렵습니다.",
    "어제 투표를 보면 {t}가 의심스럽습니다.",
    "{t}의 의견을 더 듣고 싶습니다.",
    "저는 시민입니다. {t}를 지켜봐야 합니다.",
)


class RandomMockAgent(Agent):
    """규칙 범위 안에서 무작위로 행동하는 Mock Agent (LLM 없음).

    invalid_rate 확률로 일부러 잘못된 출력을 내서 Validator 대체 경로를 연습시킨다.
    """

    def __init__(
        self,
        agent_id: str,
        seed: int | None = None,
        *,
        invalid_rate: float = 0.0,
        speak_weight: float = 0.6,
        pass_weight: float = 0.3,
        end_weight: float = 0.1,
        abstain_rate: float = 0.15,
        night_pass_rate: float = 0.1,
        delay: float = 0.0,
    ):
        super().__init__(agent_id)
        self.rng = random.Random(seed)
        self.invalid_rate = invalid_rate
        self.discussion_weights = {"SPEAK": speak_weight, "PASS": pass_weight, "END": end_weight}
        self.abstain_rate = abstain_rate
        self.night_pass_rate = night_pass_rate
        self.delay = delay  # 실시간 관전 시연용: LLM 추론 시간 흉내(초)

    def act(self, observation: dict[str, Any]) -> str:
        if self.delay > 0:
            time.sleep(self.delay)
        if self.rng.random() < self.invalid_rate:
            return self.rng.choice(
                [
                    "저는 P2에게 투표하겠습니다.",  # 설명 문장
                    '```json\n{"action":"PASS"}\n```',  # 코드 펜스
                    '{"action":"PASS","reasoning":"..."}',  # 추가 필드
                    '{"action":"FLY"}',  # 없는 행동
                ]
            )
        allowed = observation["allowed_actions"]
        targets = observation["valid_targets"]
        phase = observation["phase"]

        if phase == "DISCUSSION":
            choices = [a for a in ("SPEAK", "PASS", "END") if a in allowed]
            weights = [self.discussion_weights[a] for a in choices]
            action = self.rng.choices(choices, weights=weights)[0]
            if action == "SPEAK":
                others = [p for p in observation["alive_players"] if p != observation["self"]["player_id"]]
                line = self.rng.choice(_MOCK_LINES).format(t=self.rng.choice(others) if others else "누군가")
                return json.dumps({"action": "SPEAK", "message": line}, ensure_ascii=False)
            return json.dumps({"action": action})

        if phase == "VOTE":
            if not targets or self.rng.random() < self.abstain_rate:
                return json.dumps({"action": "ABSTAIN"})
            return json.dumps({"action": "VOTE", "target": self.rng.choice(targets)})

        if phase == "NIGHT":
            ability = next((a for a in allowed if a != "PASS"), None)
            if ability is None or not targets or self.rng.random() < self.night_pass_rate:
                return json.dumps({"action": "PASS"})
            return json.dumps({"action": ability, "target": self.rng.choice(targets)})

        return json.dumps({"action": "PASS"})
