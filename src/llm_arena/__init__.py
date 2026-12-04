"""LLM Arena — 마피아형 사회적 추론 게임 엔진.

엔진은 LLM 추론 코드와 분리되어 있으며 Mock Agent만으로 한 경기를 완주할 수 있다.
"""

from .agents import Agent, AgentSystemError, PolicyAgent, RandomMockAgent
from .engine import MatchResult, MatchRunner, run_match
from .roles import Faction, MatchStatus, Phase, Role, Winner

__all__ = [
    "Agent",
    "AgentSystemError",
    "Faction",
    "MatchResult",
    "MatchRunner",
    "MatchStatus",
    "Phase",
    "PolicyAgent",
    "RandomMockAgent",
    "Role",
    "Winner",
    "run_match",
]
