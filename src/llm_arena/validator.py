"""Agent 출력 파서 / 엄격한 JSON Validator (명세 §3).

- 출력은 단일 JSON 객체여야 한다. 설명 문장·코드 펜스·추가 속성 불허.
- 허용 필드는 action / message / target 이며 행동별로 필요한 필드만 있어야 한다.
- 위반 시 재시도 없이 페이즈별 대체 행동(DISCUSSION/NIGHT → PASS, VOTE → ABSTAIN)을 적용한다.
- 발언 내용의 진실 여부는 검증하지 않는다. 시스템 규칙만 검증한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from .roles import Phase, Role
from .rules import MAX_MESSAGE_LENGTH


class ActionType(str, Enum):
    SPEAK = "SPEAK"
    PASS = "PASS"
    END = "END"
    VOTE = "VOTE"
    ABSTAIN = "ABSTAIN"
    INVESTIGATE = "INVESTIGATE"
    PROTECT = "PROTECT"
    ATTACK = "ATTACK"


class ErrorType(str, Enum):
    NOT_TEXT = "NOT_TEXT"
    JSON_PARSE_ERROR = "JSON_PARSE_ERROR"
    DUPLICATE_KEY = "DUPLICATE_KEY"
    NOT_AN_OBJECT = "NOT_AN_OBJECT"
    MISSING_ACTION = "MISSING_ACTION"
    INVALID_ACTION_TYPE = "INVALID_ACTION_TYPE"
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    UNKNOWN_ACTION = "UNKNOWN_ACTION"
    ACTION_NOT_ALLOWED = "ACTION_NOT_ALLOWED"
    MISSING_FIELD = "MISSING_FIELD"
    UNEXPECTED_FIELD = "UNEXPECTED_FIELD"
    INVALID_MESSAGE_TYPE = "INVALID_MESSAGE_TYPE"
    EMPTY_MESSAGE = "EMPTY_MESSAGE"
    MESSAGE_TOO_LONG = "MESSAGE_TOO_LONG"
    SPEECH_LIMIT_REACHED = "SPEECH_LIMIT_REACHED"
    INVALID_TARGET_TYPE = "INVALID_TARGET_TYPE"
    UNKNOWN_TARGET = "UNKNOWN_TARGET"
    DEAD_TARGET = "DEAD_TARGET"
    SELF_TARGET = "SELF_TARGET"
    NOT_A_REVOTE_CANDIDATE = "NOT_A_REVOTE_CANDIDATE"


ALLOWED_KEYS = frozenset({"action", "message", "target"})

REQUIRED_FIELDS: dict[ActionType, frozenset[str]] = {
    ActionType.SPEAK: frozenset({"action", "message"}),
    ActionType.PASS: frozenset({"action"}),
    ActionType.END: frozenset({"action"}),
    ActionType.ABSTAIN: frozenset({"action"}),
    ActionType.VOTE: frozenset({"action", "target"}),
    ActionType.INVESTIGATE: frozenset({"action", "target"}),
    ActionType.PROTECT: frozenset({"action", "target"}),
    ActionType.ATTACK: frozenset({"action", "target"}),
}

TARGET_ACTIONS = frozenset(a for a, f in REQUIRED_FIELDS.items() if "target" in f)

# 자기 자신을 대상으로 할 수 있는 행동 (의사 자기 보호만 허용)
SELF_TARGET_ALLOWED = frozenset({ActionType.PROTECT})

FALLBACK: dict[Phase, ActionType] = {
    Phase.DISCUSSION: ActionType.PASS,
    Phase.VOTE: ActionType.ABSTAIN,
    Phase.NIGHT: ActionType.PASS,
}

_NIGHT_ACTIONS: dict[Role, tuple[ActionType, ...]] = {
    Role.MAFIA: (ActionType.ATTACK, ActionType.PASS),
    Role.POLICE: (ActionType.INVESTIGATE, ActionType.PASS),
    Role.DOCTOR: (ActionType.PROTECT, ActionType.PASS),
    Role.CITIZEN: (),  # 능력 없는 시민에게는 밤 호출 자체를 하지 않는다
}


def allowed_actions(phase: Phase, role: Role) -> tuple[ActionType, ...]:
    if phase is Phase.DISCUSSION:
        return (ActionType.SPEAK, ActionType.PASS, ActionType.END)
    if phase is Phase.VOTE:
        return (ActionType.VOTE, ActionType.ABSTAIN)
    if phase is Phase.NIGHT:
        return _NIGHT_ACTIONS[role]
    return ()


@dataclass(frozen=True)
class Action:
    type: ActionType
    message: str | None = None
    target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"action": self.type.value}
        if self.message is not None:
            d["message"] = self.message
        if self.target is not None:
            d["target"] = self.target
        return d


@dataclass(frozen=True)
class ActionContext:
    """검증에 필요한 상황 정보. 엔진이 행동 기회마다 만든다."""

    phase: Phase
    actor: str
    role: Role
    players: Sequence[str]
    alive: Sequence[str]
    speeches_left: int = 0
    revote_candidates: Sequence[str] | None = None

    def allowed(self) -> tuple[ActionType, ...]:
        return allowed_actions(self.phase, self.role)

    def valid_targets(self, action: ActionType) -> list[str]:
        if action not in TARGET_ACTIONS:
            return []
        if action is ActionType.VOTE and self.revote_candidates is not None:
            pool = [p for p in self.revote_candidates if p in self.alive]
        else:
            pool = list(self.alive)
        if action not in SELF_TARGET_ALLOWED:
            pool = [p for p in pool if p != self.actor]
        return pool


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    applied: Action
    parsed: Any = None
    error_type: ErrorType | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "parsed": self.parsed,
            "error_type": self.error_type.value if self.error_type else None,
            "error_detail": self.error_detail,
            "applied": self.applied.to_dict(),
        }


class _Invalid(Exception):
    def __init__(self, error_type: ErrorType, detail: str):
        super().__init__(detail)
        self.error_type = error_type
        self.detail = detail


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise _Invalid(ErrorType.DUPLICATE_KEY, f"duplicate keys: {dupes}")
    return dict(pairs)


def _reject_constant(name: str) -> Any:
    raise _Invalid(ErrorType.JSON_PARSE_ERROR, f"non-standard JSON constant: {name}")


def _parse(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise _Invalid(ErrorType.NOT_TEXT, f"output is {type(raw).__name__}, not str")
    try:
        obj = json.loads(raw, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except _Invalid:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise _Invalid(ErrorType.JSON_PARSE_ERROR, str(exc)) from None
    if not isinstance(obj, dict):
        raise _Invalid(ErrorType.NOT_AN_OBJECT, f"top-level JSON is {type(obj).__name__}")
    return obj


def _check(obj: dict[str, Any], ctx: ActionContext) -> Action:
    if "action" not in obj:
        raise _Invalid(ErrorType.MISSING_ACTION, "missing 'action'")
    if not isinstance(obj["action"], str):
        raise _Invalid(ErrorType.INVALID_ACTION_TYPE, "'action' must be a string")

    unknown = sorted(set(obj) - ALLOWED_KEYS)
    if unknown:
        raise _Invalid(ErrorType.UNKNOWN_FIELD, f"unknown fields: {unknown}")

    try:
        action = ActionType(obj["action"])
    except ValueError:
        raise _Invalid(ErrorType.UNKNOWN_ACTION, f"unknown action {obj['action']!r}") from None

    allowed = ctx.allowed()
    if action not in allowed:
        raise _Invalid(
            ErrorType.ACTION_NOT_ALLOWED,
            f"{action.value} not allowed for {ctx.role.value} in {ctx.phase.value}",
        )

    required = REQUIRED_FIELDS[action]
    missing = sorted(required - set(obj))
    if missing:
        raise _Invalid(ErrorType.MISSING_FIELD, f"{action.value} requires {missing}")
    extra = sorted(set(obj) - required)
    if extra:
        raise _Invalid(ErrorType.UNEXPECTED_FIELD, f"{action.value} must not include {extra}")

    if action is ActionType.SPEAK:
        message = obj["message"]
        if not isinstance(message, str):
            raise _Invalid(ErrorType.INVALID_MESSAGE_TYPE, "'message' must be a string")
        if not message.strip():
            raise _Invalid(ErrorType.EMPTY_MESSAGE, "message is empty or whitespace only")
        if len(message) > MAX_MESSAGE_LENGTH:
            raise _Invalid(
                ErrorType.MESSAGE_TOO_LONG,
                f"message length {len(message)} > {MAX_MESSAGE_LENGTH}",
            )
        if ctx.speeches_left <= 0:
            raise _Invalid(ErrorType.SPEECH_LIMIT_REACHED, "no speeches left today")
        return Action(action, message=message)

    if action in TARGET_ACTIONS:
        target = obj["target"]
        if not isinstance(target, str):
            raise _Invalid(ErrorType.INVALID_TARGET_TYPE, "'target' must be a string")
        if target not in ctx.players:
            raise _Invalid(ErrorType.UNKNOWN_TARGET, f"unknown player {target!r}")
        if target not in ctx.alive:
            raise _Invalid(ErrorType.DEAD_TARGET, f"{target} is dead")
        if target == ctx.actor and action not in SELF_TARGET_ALLOWED:
            raise _Invalid(ErrorType.SELF_TARGET, f"{action.value} cannot target self")
        if (
            action is ActionType.VOTE
            and ctx.revote_candidates is not None
            and target not in ctx.revote_candidates
        ):
            raise _Invalid(
                ErrorType.NOT_A_REVOTE_CANDIDATE,
                f"{target} is not a revote candidate {list(ctx.revote_candidates)}",
            )
        return Action(action, target=target)

    return Action(action)


def validate(raw: Any, ctx: ActionContext) -> ValidationResult:
    """Agent의 원본 출력을 검증하고 적용할 행동을 돌려준다. 재시도는 하지 않는다."""
    parsed: Any = None
    try:
        parsed = _parse(raw)
        action = _check(parsed, ctx)
    except _Invalid as inv:
        return ValidationResult(
            valid=False,
            applied=Action(FALLBACK[ctx.phase]),
            parsed=parsed,
            error_type=inv.error_type,
            error_detail=inv.detail,
        )
    return ValidationResult(valid=True, applied=action, parsed=parsed)


def context_from_observation(observation: dict[str, Any]) -> ActionContext:
    """Observation만으로 검증 컨텍스트를 복원한다(PoC·오프라인 검증용)."""
    ctx = observation.get("phase_context") or {}
    return ActionContext(
        phase=Phase(observation["phase"]),
        actor=observation["self"]["player_id"],
        role=Role(observation["self"]["role"]),
        players=tuple(observation["players"]),
        alive=tuple(observation["alive_players"]),
        speeches_left=int(ctx.get("remaining_speeches", 0)),
        revote_candidates=tuple(ctx["revote_candidates"]) if ctx.get("revote_candidates") else None,
    )
