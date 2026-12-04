"""Model Runner 인터페이스와 LLM Agent.

엔진은 이 모듈의 추상 인터페이스만 안다. 실제 Gemma 4 + PEFT 구현은 hf_runner.py에 있고,
torch/transformers/peft는 그 모듈 안에서만 import한다(엔진·테스트는 ML 라이브러리 없이 동작).

구조: Base Model 1개를 공유하고, Agent마다 LoRA Adapter를 골라 순차 추론한다.
adapter=None은 Adapter 없이 Base Model로 추론한다는 뜻이다(학습 전 비교용).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from .agents import Agent
from .prompt import PROMPT_VERSION, build_messages

Messages = Sequence[dict[str, str]]


@dataclass(frozen=True)
class GenerationConfig:
    """생성 설정. 기본값은 Gemma 4 모델 카드의 권장 샘플링(temperature 1.0, top_p 0.95, top_k 64).

    max_new_tokens는 제안값이다(300자 발언 + JSON을 담을 정도). 실제 실험 후 조정한다.
    """

    max_new_tokens: int = 384
    do_sample: bool = True
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    enable_thinking: bool = False  # 명세: 초기 OFF, 이후 ON/OFF 비교

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    adapter: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ContextLengthExceeded(Exception):
    """입력이 설정한 최대 길이를 넘음. Context 초과 정책은 미확정이므로(명세 §9)
    잘라내지 않고 시스템 오류로 경기를 중단한다(제안)."""


class ModelRunner(ABC):
    @abstractmethod
    def generate(self, adapter: str | None, messages: Messages) -> GenerationResult:
        """adapter를 선택해 메시지에 대한 응답 텍스트를 생성한다. 실패 시 예외를 던진다."""

    def describe(self) -> dict[str, Any]:
        """로그에 남길 Base Model/추론 설정."""
        return {"runner": type(self).__name__}


class ScriptedRunner(ModelRunner):
    """테스트용 Runner. 함수로 응답을 정한다(GPU·모델 불필요)."""

    def __init__(self, respond: Callable[[str | None, Messages], str]):
        self.respond = respond
        self.calls: list[tuple[str | None, list[dict[str, str]]]] = []

    def generate(self, adapter: str | None, messages: Messages) -> GenerationResult:
        self.calls.append((adapter, [dict(m) for m in messages]))
        start = time.perf_counter()
        text = self.respond(adapter, messages)
        return GenerationResult(text=text, adapter=adapter, latency_s=time.perf_counter() - start)


class LLMAgent(Agent):
    """Observation → Prompt Builder → Model Runner → 원본 텍스트.

    출력 검증은 엔진의 Validator가 한다. Runner의 예외(OOM, 모델 서버 오류 등)는
    그대로 올라가 엔진이 시스템 장애로 기록하고 경기를 중단한다.
    """

    def __init__(
        self,
        agent_id: str,
        runner: ModelRunner,
        adapter: str | None,
        prompt_builder: Callable[[dict[str, Any]], list[dict[str, str]]] = build_messages,
    ):
        super().__init__(agent_id)
        self.runner = runner
        self.adapter = adapter
        self.prompt_builder = prompt_builder
        self.last_call_info: dict[str, Any] | None = None

    def begin_match(self, match_id: str, player_id: str) -> None:
        self.last_call_info = None  # 경기 간 상태를 넘기지 않는다

    def act(self, observation: dict[str, Any]) -> str:
        messages = self.prompt_builder(observation)
        result = self.runner.generate(self.adapter, messages)
        self.last_call_info = {
            "adapter": result.adapter,
            "prompt_version": PROMPT_VERSION,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "generation_s": None if result.latency_s is None else round(result.latency_s, 4),
            **result.extra,
        }
        return result.text
