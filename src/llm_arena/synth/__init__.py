"""합성 학습 데이터 생성 (엔진 기반).

엔진으로 실제 게임 상황(Observation)을 만들고, 성향별 규칙 정책이 그 상황에서
볼 수 있는 정보만으로 행동과 발언을 정한다. 학습 입력은 실제 경기 프롬프트와 같다.
"""

from .agent import STYLES, STYLE_KO, SynthAgent

__all__ = ["STYLES", "STYLE_KO", "SynthAgent"]
