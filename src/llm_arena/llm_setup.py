"""LLM 설정 파일(JSON)로 Runner와 Adapter 슬롯별 Agent를 만든다.

설정 예시는 configs/llm.example.json 참고. adapters의 값이 null이면 그 슬롯은 Base Model로 추론한다.
"""

from __future__ import annotations

from pathlib import Path

from .rotation import ADAPTER_SLOTS
from .runner import LLMAgent, ModelRunner


ML_INSTALL_HINT = (
    "GPU 추론 패키지가 없습니다. CUDA 빌드 torch를 설치한 뒤 `pip install -e \".[ml]\"` 를 실행하세요 "
    "(docs/LOCAL_SETUP.md 3절)."
)


def load_runner(config_path: str | Path):
    from .hf_runner import HFPeftRunner, HFRunnerConfig

    cfg = HFRunnerConfig.from_json(config_path)
    missing = [s for s in ADAPTER_SLOTS if s not in cfg.adapters]
    if missing:
        raise ValueError(f"config 'adapters' must define slots {ADAPTER_SLOTS} (missing {missing}); use null for base model")
    try:
        return HFPeftRunner(cfg)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"torch", "transformers", "peft", "accelerate", "bitsandbytes"}:
            raise SystemExit(f"{ML_INSTALL_HINT}\n(없는 모듈: {exc.name})") from None
        raise


def agents_by_slot(runner: ModelRunner, adapters: dict[str, str | None]) -> dict[str, LLMAgent]:
    agents = {}
    for slot in ADAPTER_SLOTS:
        path = adapters.get(slot)
        label = Path(path).name if path else "base"
        agents[slot] = LLMAgent(f"{slot}:{label}", runner, adapter=slot)
    return agents
