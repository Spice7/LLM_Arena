"""게임 규칙 상수와 결정 사항.

[확정] 값은 docs/LLM_ARENA_SPEC.md §1~§3 기준이며 임의로 바꾸지 않는다.

명세 §9 미확정 항목 — 2026-12-01 사용자 결정 (명세의 초기 제안 채택):
  1. 유효표 0표(전원 기권/무효): 재투표 없이 탈락 없음. 재투표에서 0표여도 동일.
  2. 동률 판단에서 기권은 후보가 아니다. 후보별 득표수만 비교한다.
  3. 마피아는 자기 자신을 공격할 수 없다(다른 생존자만 대상).
  4. 공백만 있거나 빈 SPEAK message는 거부하고 PASS로 대체한다.
  5. 다음 발언자는 '당일 발언 기회를 적게 받은 Agent' 우선(발언 횟수 아님), 동률은 무작위.

엔진 구현 중 임시로 정한 사항 (명세에 없음 — 제안, 협의 필요):
  - 토론의 PASS/END는 적용된 행동만 공개 이벤트로 남긴다
    (무효 응답이 PASS로 바뀌었다는 사실은 서버 로그에만 남음).
  - 종료 조건이 동시에 성립하면 ALL_ENDED_OR_EXHAUSTED > ALL_PASS > MAX_STEPS 순으로 사유를 기록한다.
  - JSON 앞뒤 공백/줄바꿈은 허용한다(설명 문장·코드 펜스는 불허).
  - 5경기 세트에서 Adapter 슬롯 A~E는 매 경기 P1~P5에 고정 배치한다(rotation.py).
  - 입력이 max_input_tokens를 넘으면 잘라내지 않고 시스템 오류로 경기를 중단한다(runner.py).
  - 프롬프트 언어는 한국어(prompt.py, PROMPT_VERSION으로 로그에 기록).
"""

from __future__ import annotations

from .roles import Role

PLAYER_IDS: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")

ROLE_COMPOSITION: tuple[Role, ...] = (
    Role.MAFIA,
    Role.POLICE,
    Role.DOCTOR,
    Role.CITIZEN,
    Role.CITIZEN,
)

MAX_DAYS = 6
MAX_SPEECHES_PER_DAY = 5
MAX_DISCUSSION_STEPS = 40
MAX_MESSAGE_LENGTH = 300  # 파싱된 문자열의 Python len() 기준

NIGHT_ROLES: tuple[Role, ...] = (Role.MAFIA, Role.POLICE, Role.DOCTOR)
