"""토론 상태·투표 집계·밤 해결의 단위 테스트."""

import random
import unittest

from tests.helpers import FIXED_ROLES

from llm_arena.discussion import DiscussionEndReason, DiscussionState
from llm_arena.night import resolve_night
from llm_arena.state import PlayerState
from llm_arena.validator import Action, ActionType
from llm_arena.voting import NoEliminationReason, VoteOutcome, decide, tally

ALL = ("P1", "P2", "P3", "P4", "P5")
SPEAK = Action(ActionType.SPEAK, message="hi")
PASS = Action(ActionType.PASS)
END = Action(ActionType.END)


def turn(ds, pid, action):
    ds.begin_turn(pid)
    ds.apply(pid, action)


class DiscussionTest(unittest.TestCase):
    def test_five_speeches_then_exhausted(self):
        ds = DiscussionState.start(ALL)
        for _ in range(5):
            turn(ds, "P1", SPEAK)
        self.assertEqual(ds.speeches_left("P1"), 0)
        self.assertNotIn("P1", ds.candidates())
        with self.assertRaises(RuntimeError):
            ds.begin_turn("P1")

    def test_speak_resets_other_pass_states(self):
        ds = DiscussionState.start(ALL)
        turn(ds, "P1", PASS)
        turn(ds, "P2", PASS)
        self.assertEqual(ds.candidates(), ["P3", "P4", "P5"])
        turn(ds, "P3", SPEAK)
        self.assertEqual(ds.candidates(), list(ALL))

    def test_end_survives_other_speech(self):
        ds = DiscussionState.start(ALL)
        turn(ds, "P1", END)
        turn(ds, "P2", SPEAK)
        self.assertNotIn("P1", ds.candidates())
        self.assertNotIn("P1", ds.eligible())

    def test_all_pass_ends_without_converting_to_end(self):
        ds = DiscussionState.start(ALL)
        for p in ALL:
            turn(ds, p, PASS)
        self.assertIs(ds.end_reason(), DiscussionEndReason.ALL_PASS)
        self.assertEqual(ds.ended, set())

    def test_all_pass_counts_only_eligible(self):
        ds = DiscussionState.start(ALL)
        for p in ("P1", "P2", "P3"):
            turn(ds, p, END)
        turn(ds, "P4", PASS)
        self.assertIsNone(ds.end_reason())
        turn(ds, "P5", PASS)
        self.assertIs(ds.end_reason(), DiscussionEndReason.ALL_PASS)

    def test_all_ended_or_exhausted(self):
        ds = DiscussionState.start(ALL)
        for p in ("P1", "P2", "P3", "P4"):
            turn(ds, p, END)
        for _ in range(5):
            turn(ds, "P5", SPEAK)
        self.assertIs(ds.end_reason(), DiscussionEndReason.ALL_ENDED_OR_EXHAUSTED)

    def test_max_40_steps(self):
        ds = DiscussionState.start(ALL)
        # 한 라운드: 네 명 PASS 후 한 명 SPEAK(→ PASS 해제). 발언자를 돌려가며 8라운드 = 40 Step.
        for rnd in range(8):
            speaker = ALL[rnd % 5]
            for pid in ALL:
                if pid != speaker:
                    self.assertIsNone(ds.end_reason())
                    turn(ds, pid, PASS)
            self.assertIsNone(ds.end_reason())
            turn(ds, speaker, SPEAK)
        self.assertEqual(ds.steps, 40)
        self.assertTrue(ds.candidates())  # 아직 발언 가능하지만
        self.assertIs(ds.end_reason(), DiscussionEndReason.MAX_STEPS)  # 40 Step 상한으로 종료

    def test_first_speaker_random_among_alive(self):
        firsts = set()
        for seed in range(60):
            ds = DiscussionState.start(ALL)
            firsts.add(ds.next_speaker(random.Random(seed)))
        self.assertEqual(firsts, set(ALL))

    def test_priority_by_opportunities_not_speeches(self):
        ds = DiscussionState.start(ALL)
        turn(ds, "P1", PASS)  # 기회 1, 발언 0
        turn(ds, "P2", SPEAK)  # 기회 1, 발언 1 → P1의 PASS 해제
        for seed in range(30):
            nxt = ds.next_speaker(random.Random(seed))
            # 기회 0회인 P3~P5만 선택된다(P1은 발언 0회지만 기회는 1회)
            self.assertIn(nxt, ("P3", "P4", "P5"))

    def test_opportunity_balance_over_a_day(self):
        ds = DiscussionState.start(ALL)
        rng = random.Random(1)
        while ds.end_reason() is None and ds.steps < 20:
            pid = ds.next_speaker(rng)
            ds.begin_turn(pid)
            ds.apply(pid, SPEAK)
            counts = list(ds.opportunities.values())
            self.assertLessEqual(max(counts) - min(counts), 1)


def ballots(**kw):
    out = {}
    for voter, target in kw.items():
        out[voter] = Action(ActionType.ABSTAIN) if target is None else Action(ActionType.VOTE, target=target)
    return out


class VotingTest(unittest.TestCase):
    def test_single_leader_eliminated(self):
        t = tally(ballots(P1="P4", P2="P4", P3=None, P4="P3", P5="P3", ), ALL)
        self.assertEqual(t.counts, {"P3": 2, "P4": 2})
        d = decide(t, 1)
        self.assertIs(d.outcome, VoteOutcome.REVOTE)
        self.assertEqual(d.revote_candidates, ["P3", "P4"])

    def test_clear_winner(self):
        t = tally(ballots(P1="P4", P2="P4", P3="P4", P4="P3", P5=None), ALL)
        d = decide(t, 1)
        self.assertIs(d.outcome, VoteOutcome.ELIMINATED)
        self.assertEqual(d.eliminated, "P4")
        self.assertEqual(t.ballots["P5"], {"choice": "ABSTAIN", "target": None})
        self.assertEqual(t.abstentions, 1)

    def test_revote_tie_no_elimination(self):
        t = tally(ballots(P1="P4", P2="P3", P3="P4", P4="P3", P5=None), ALL)
        d = decide(t, 2)
        self.assertIs(d.outcome, VoteOutcome.NO_ELIMINATION)
        self.assertIs(d.reason, NoEliminationReason.REVOTE_TIE)

    def test_zero_valid_votes_no_elimination_no_revote(self):  # 사용자 확정 2026-12-01
        t = tally(ballots(P1=None, P2=None, P3=None, P4=None, P5=None), ALL)
        for rnd in (1, 2):
            d = decide(t, rnd)
            self.assertIs(d.outcome, VoteOutcome.NO_ELIMINATION)
            self.assertIs(d.reason, NoEliminationReason.NO_VALID_VOTES)

    def test_abstain_majority_is_not_a_candidate(self):  # 사용자 확정 2026-12-01
        t = tally(ballots(P1=None, P2=None, P3=None, P4="P2", P5=None), ALL)
        d = decide(t, 1)
        self.assertIs(d.outcome, VoteOutcome.ELIMINATED)
        self.assertEqual(d.eliminated, "P2")


class NightResolveTest(unittest.TestCase):
    def setUp(self):
        self.players = {p: PlayerState(p, r, f"a-{p}") for p, r in FIXED_ROLES.items()}

    def test_protect_blocks_attack(self):
        r = resolve_night(self.players, {
            "P1": Action(ActionType.ATTACK, target="P4"),
            "P3": Action(ActionType.PROTECT, target="P4"),
        })
        self.assertIsNone(r.killed)
        self.assertTrue(r.attack_blocked)

    def test_doctor_self_protect_survives_attack(self):
        r = resolve_night(self.players, {
            "P1": Action(ActionType.ATTACK, target="P3"),
            "P3": Action(ActionType.PROTECT, target="P3"),
        })
        self.assertIsNone(r.killed)

    def test_unprotected_attack_kills(self):
        r = resolve_night(self.players, {
            "P1": Action(ActionType.ATTACK, target="P4"),
            "P3": Action(ActionType.PROTECT, target="P5"),
        })
        self.assertEqual(r.killed, "P4")
        self.assertFalse(r.attack_blocked)

    def test_police_result(self):
        r = resolve_night(self.players, {"P2": Action(ActionType.INVESTIGATE, target="P1")})
        self.assertEqual(r.investigate_result, "MAFIA")
        self.assertTrue(r.police_result_delivered)
        r = resolve_night(self.players, {"P2": Action(ActionType.INVESTIGATE, target="P4")})
        self.assertEqual(r.investigate_result, "NOT_MAFIA")

    def test_police_killed_gets_no_result(self):
        r = resolve_night(self.players, {
            "P1": Action(ActionType.ATTACK, target="P2"),
            "P2": Action(ActionType.INVESTIGATE, target="P1"),
        })
        self.assertEqual(r.killed, "P2")
        self.assertFalse(r.police_result_delivered)

    def test_investigation_does_not_kill(self):
        r = resolve_night(self.players, {"P2": Action(ActionType.INVESTIGATE, target="P1")})
        self.assertIsNone(r.killed)

    def test_mafia_pass(self):
        r = resolve_night(self.players, {"P1": PASS})
        self.assertIsNone(r.killed)
        self.assertFalse(r.attack_blocked)


if __name__ == "__main__":
    unittest.main()
