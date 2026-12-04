import unittest

from llm_arena.roles import Phase, Role
from llm_arena.validator import ActionContext, ActionType, ErrorType, validate

ALL = ("P1", "P2", "P3", "P4", "P5")


def ctx(phase=Phase.DISCUSSION, actor="P1", role=Role.CITIZEN, alive=ALL, speeches_left=5, revote=None):
    return ActionContext(
        phase=phase, actor=actor, role=role, players=ALL, alive=alive,
        speeches_left=speeches_left, revote_candidates=revote,
    )


class ValidatorTestCase(unittest.TestCase):
    def assertValid(self, raw, c, action=None):
        r = validate(raw, c)
        self.assertTrue(r.valid, f"{raw!r} → {r.error_type}: {r.error_detail}")
        if action:
            self.assertIs(r.applied.type, action)
        return r

    def assertInvalid(self, raw, c, error, fallback):
        r = validate(raw, c)
        self.assertFalse(r.valid, f"{raw!r} should be invalid")
        self.assertIs(r.error_type, error, r.error_detail)
        self.assertIs(r.applied.type, fallback)
        self.assertIsNone(r.applied.target)
        self.assertIsNone(r.applied.message)
        return r


class SpeakTest(ValidatorTestCase):
    def test_300_chars_including_spaces_and_newlines_allowed(self):
        msg = ("가 나\n" * 75)  # 4글자 × 75 = 300 (공백·줄바꿈 포함)
        self.assertEqual(len(msg), 300)
        r = self.assertValid(f'{{"action":"SPEAK","message":{__import__("json").dumps(msg)}}}', ctx(), ActionType.SPEAK)
        self.assertEqual(r.applied.message, msg)

    def test_301_chars_becomes_pass(self):
        import json

        msg = "가" * 300 + " "
        self.assertEqual(len(msg), 301)
        self.assertInvalid(json.dumps({"action": "SPEAK", "message": msg}), ctx(), ErrorType.MESSAGE_TOO_LONG, ActionType.PASS)

    def test_length_counts_parsed_string_not_escapes(self):
        import json

        msg = "\n" * 300  # JSON 원문에서는 600자 이상이지만 파싱 결과는 300자
        raw = json.dumps({"action": "SPEAK", "message": msg + "a"})
        self.assertInvalid(raw, ctx(), ErrorType.MESSAGE_TOO_LONG, ActionType.PASS)
        raw_ok = json.dumps({"action": "SPEAK", "message": "a" + "\n" * 299})
        self.assertValid(raw_ok, ctx())

    def test_empty_and_whitespace_message_rejected(self):
        for msg in ('""', '"   "', '"\\n\\t"'):
            self.assertInvalid(f'{{"action":"SPEAK","message":{msg}}}', ctx(), ErrorType.EMPTY_MESSAGE, ActionType.PASS)

    def test_message_must_be_string(self):
        self.assertInvalid('{"action":"SPEAK","message":123}', ctx(), ErrorType.INVALID_MESSAGE_TYPE, ActionType.PASS)

    def test_speak_without_message(self):
        self.assertInvalid('{"action":"SPEAK"}', ctx(), ErrorType.MISSING_FIELD, ActionType.PASS)

    def test_speak_with_target_is_extra_field(self):
        self.assertInvalid('{"action":"SPEAK","message":"hi","target":"P2"}', ctx(), ErrorType.UNEXPECTED_FIELD, ActionType.PASS)

    def test_speech_limit(self):
        self.assertInvalid('{"action":"SPEAK","message":"hi"}', ctx(speeches_left=0), ErrorType.SPEECH_LIMIT_REACHED, ActionType.PASS)


class FormatTest(ValidatorTestCase):
    def test_simple_actions(self):
        self.assertValid('{"action":"PASS"}', ctx(), ActionType.PASS)
        self.assertValid('{"action":"END"}', ctx(), ActionType.END)
        self.assertValid('{"action":"ABSTAIN"}', ctx(Phase.VOTE), ActionType.ABSTAIN)

    def test_surrounding_whitespace_allowed(self):
        self.assertValid('  {"action":"PASS"}\n', ctx())

    def test_not_json(self):
        self.assertInvalid("저는 PASS 하겠습니다.", ctx(), ErrorType.JSON_PARSE_ERROR, ActionType.PASS)

    def test_code_fence_rejected(self):
        self.assertInvalid('```json\n{"action":"PASS"}\n```', ctx(), ErrorType.JSON_PARSE_ERROR, ActionType.PASS)

    def test_text_after_json_rejected(self):
        self.assertInvalid('{"action":"PASS"} 이유: 없음', ctx(), ErrorType.JSON_PARSE_ERROR, ActionType.PASS)

    def test_two_objects_rejected(self):
        self.assertInvalid('{"action":"PASS"}{"action":"END"}', ctx(), ErrorType.JSON_PARSE_ERROR, ActionType.PASS)

    def test_not_an_object(self):
        self.assertInvalid('["PASS"]', ctx(), ErrorType.NOT_AN_OBJECT, ActionType.PASS)
        self.assertInvalid('"PASS"', ctx(), ErrorType.NOT_AN_OBJECT, ActionType.PASS)

    def test_extra_fields_rejected(self):
        for key in ("reasoning", "confidence", "thought"):
            self.assertInvalid(f'{{"action":"PASS","{key}":"x"}}', ctx(), ErrorType.UNKNOWN_FIELD, ActionType.PASS)

    def test_message_on_pass_rejected(self):
        self.assertInvalid('{"action":"PASS","message":"x"}', ctx(), ErrorType.UNEXPECTED_FIELD, ActionType.PASS)

    def test_target_on_abstain_rejected(self):
        self.assertInvalid('{"action":"ABSTAIN","target":"P2"}', ctx(Phase.VOTE), ErrorType.UNEXPECTED_FIELD, ActionType.ABSTAIN)

    def test_duplicate_keys_rejected(self):
        self.assertInvalid('{"action":"SPEAK","action":"PASS"}', ctx(), ErrorType.DUPLICATE_KEY, ActionType.PASS)

    def test_missing_or_non_string_action(self):
        self.assertInvalid('{"message":"hi"}', ctx(), ErrorType.MISSING_ACTION, ActionType.PASS)
        self.assertInvalid('{"action":1}', ctx(), ErrorType.INVALID_ACTION_TYPE, ActionType.PASS)

    def test_action_is_case_sensitive(self):
        self.assertInvalid('{"action":"pass"}', ctx(), ErrorType.UNKNOWN_ACTION, ActionType.PASS)

    def test_non_text_output(self):
        self.assertInvalid(None, ctx(), ErrorType.NOT_TEXT, ActionType.PASS)

    def test_action_not_allowed_in_phase(self):
        self.assertInvalid('{"action":"VOTE","target":"P2"}', ctx(Phase.DISCUSSION), ErrorType.ACTION_NOT_ALLOWED, ActionType.PASS)
        self.assertInvalid('{"action":"PASS"}', ctx(Phase.VOTE), ErrorType.ACTION_NOT_ALLOWED, ActionType.ABSTAIN)
        self.assertInvalid('{"action":"SPEAK","message":"hi"}', ctx(Phase.VOTE), ErrorType.ACTION_NOT_ALLOWED, ActionType.ABSTAIN)


class VoteTest(ValidatorTestCase):
    def test_vote_other_alive(self):
        r = self.assertValid('{"action":"VOTE","target":"P2"}', ctx(Phase.VOTE), ActionType.VOTE)
        self.assertEqual(r.applied.target, "P2")

    def test_self_vote_rejected(self):
        self.assertInvalid('{"action":"VOTE","target":"P1"}', ctx(Phase.VOTE), ErrorType.SELF_TARGET, ActionType.ABSTAIN)

    def test_dead_target_rejected(self):
        c = ctx(Phase.VOTE, alive=("P1", "P2", "P4", "P5"))
        self.assertInvalid('{"action":"VOTE","target":"P3"}', c, ErrorType.DEAD_TARGET, ActionType.ABSTAIN)

    def test_unknown_target_rejected(self):
        self.assertInvalid('{"action":"VOTE","target":"P9"}', ctx(Phase.VOTE), ErrorType.UNKNOWN_TARGET, ActionType.ABSTAIN)
        self.assertInvalid('{"action":"VOTE","target":2}', ctx(Phase.VOTE), ErrorType.INVALID_TARGET_TYPE, ActionType.ABSTAIN)

    def test_vote_without_target(self):
        self.assertInvalid('{"action":"VOTE"}', ctx(Phase.VOTE), ErrorType.MISSING_FIELD, ActionType.ABSTAIN)

    def test_revote_only_tied_candidates(self):
        c = ctx(Phase.VOTE, revote=("P2", "P3"))
        self.assertValid('{"action":"VOTE","target":"P3"}', c)
        self.assertValid('{"action":"ABSTAIN"}', c)
        self.assertInvalid('{"action":"VOTE","target":"P4"}', c, ErrorType.NOT_A_REVOTE_CANDIDATE, ActionType.ABSTAIN)

    def test_revote_candidate_cannot_vote_self(self):
        c = ctx(Phase.VOTE, actor="P2", revote=("P2", "P3"))
        self.assertInvalid('{"action":"VOTE","target":"P2"}', c, ErrorType.SELF_TARGET, ActionType.ABSTAIN)


class NightTest(ValidatorTestCase):
    def test_police_investigate(self):
        self.assertValid('{"action":"INVESTIGATE","target":"P3"}', ctx(Phase.NIGHT, role=Role.POLICE), ActionType.INVESTIGATE)

    def test_police_self_investigate_rejected(self):
        self.assertInvalid('{"action":"INVESTIGATE","target":"P1"}', ctx(Phase.NIGHT, role=Role.POLICE), ErrorType.SELF_TARGET, ActionType.PASS)

    def test_doctor_self_protect_allowed(self):
        self.assertValid('{"action":"PROTECT","target":"P1"}', ctx(Phase.NIGHT, role=Role.DOCTOR), ActionType.PROTECT)

    def test_mafia_self_attack_rejected(self):  # 사용자 확정 2026-12-01
        self.assertInvalid('{"action":"ATTACK","target":"P1"}', ctx(Phase.NIGHT, role=Role.MAFIA), ErrorType.SELF_TARGET, ActionType.PASS)

    def test_dead_target_rejected_at_night(self):
        alive = ("P1", "P2", "P4", "P5")
        for role, act in ((Role.MAFIA, "ATTACK"), (Role.POLICE, "INVESTIGATE"), (Role.DOCTOR, "PROTECT")):
            self.assertInvalid(f'{{"action":"{act}","target":"P3"}}', ctx(Phase.NIGHT, role=role, alive=alive), ErrorType.DEAD_TARGET, ActionType.PASS)

    def test_wrong_role_ability_rejected(self):
        self.assertInvalid('{"action":"ATTACK","target":"P2"}', ctx(Phase.NIGHT, role=Role.DOCTOR), ErrorType.ACTION_NOT_ALLOWED, ActionType.PASS)
        self.assertInvalid('{"action":"PROTECT","target":"P2"}', ctx(Phase.NIGHT, role=Role.CITIZEN), ErrorType.ACTION_NOT_ALLOWED, ActionType.PASS)

    def test_night_pass(self):
        self.assertValid('{"action":"PASS"}', ctx(Phase.NIGHT, role=Role.MAFIA), ActionType.PASS)

    def test_valid_targets(self):
        self.assertEqual(ctx(Phase.NIGHT, role=Role.DOCTOR).valid_targets(ActionType.PROTECT), list(ALL))
        self.assertEqual(ctx(Phase.NIGHT, role=Role.MAFIA).valid_targets(ActionType.ATTACK), ["P2", "P3", "P4", "P5"])
        self.assertEqual(ctx(Phase.VOTE, revote=("P2", "P3")).valid_targets(ActionType.VOTE), ["P2", "P3"])


if __name__ == "__main__":
    unittest.main()
