"""엔진 통합 테스트: 명세 §8 수용 시나리오 (1~3단계 범위)."""

import json
import unittest

from tests.helpers import (
    ABSTAIN, END, FIXED_ROLES, PASS, comparable, events_of, j, make_agents, phased, vote,
)

from llm_arena.agents import AgentSystemError, PolicyAgent, RandomMockAgent
from llm_arena.engine import run_match
from llm_arena.events import EventType, Scope
from llm_arena.roles import MatchStatus, Role, Winner
from llm_arena.rules import PLAYER_IDS

PUBLIC_TYPES = {
    "MATCH_START", "PHASE_START", "SPEECH", "PLAYER_PASSED", "PLAYER_ENDED_DISCUSSION",
    "VOTE_ROUND_START", "VOTE_RESULT", "PLAYER_ELIMINATED", "NO_ELIMINATION", "NIGHT_RESULT", "MATCH_END",
}
PRIVATE_TYPES = {"ROLE_ASSIGNED", "NIGHT_ACTION_RECORD"}


def run(policies=None, default=None, roles=FIXED_ROLES, seed=1):
    agents = make_agents(policies, default)
    return run_match("m-test", agents, seed=seed, roles=roles), agents


def night_target(target):
    """밤에 능력 행동을 target에게 쓰는 응답."""
    def policy(obs):
        ability = next(a for a in obs["allowed_actions"] if a != "PASS")
        return j(action=ability, target=target)
    return policy


def phase_starts(result):
    return [(e.day, e.data["phase"]) for e in events_of(result, EventType.PHASE_START)]


class FlowTest(unittest.TestCase):
    def test_day1_starts_with_discussion_then_vote_then_night(self):
        result, _ = run()
        self.assertEqual(phase_starts(result)[:4], [(1, "DISCUSSION"), (1, "VOTE"), (1, "NIGHT"), (2, "DISCUSSION")])

    def test_citizen_win_checked_right_after_vote(self):
        everyone_votes_p1 = phased(vote=lambda o: vote("P1") if o["self"]["player_id"] != "P1" else vote("P2"))
        result, _ = run(default=everyone_votes_p1)
        self.assertIs(result.winner, Winner.CITIZEN_WIN)
        self.assertEqual(result.final_day, 1)
        self.assertNotIn((1, "NIGHT"), phase_starts(result))

    def test_mafia_win_checked_right_after_night(self):
        kills = iter(["P4", "P5", "P2"])
        mafia = phased(night=lambda o: j(action="ATTACK", target=next(kills)))
        doctor = phased(night=night_target("P3"))  # 매일 자기 보호
        result, _ = run({"P1": mafia, "P3": doctor})
        self.assertIs(result.winner, Winner.MAFIA_WIN)
        self.assertEqual(result.final_day, 3)
        self.assertEqual(phase_starts(result)[-1], (3, "NIGHT"))

    def test_draw_after_day6_night(self):
        result, _ = run()
        self.assertIs(result.status, MatchStatus.COMPLETED)
        self.assertIs(result.winner, Winner.DRAW)
        self.assertEqual(result.final_day, 6)
        starts = phase_starts(result)
        self.assertEqual(len(starts), 18)
        self.assertEqual(starts[-1], (6, "NIGHT"))
        self.assertEqual(result.summary()["winner"], "DRAW")


class DiscussionEngineTest(unittest.TestCase):
    def test_all_pass_closes_discussion(self):
        result, _ = run(default=phased(discussion=PASS))
        closed = events_of(result, EventType.DISCUSSION_CLOSED)[0]
        self.assertEqual(closed.data["reason"], "ALL_PASS")
        self.assertEqual(closed.data["steps"], 5)
        self.assertEqual(closed.data["ended"], [])
        self.assertIs(closed.visibility.scope, Scope.SERVER)

    def test_speech_exhaustion(self):
        result, _ = run(default=phased(discussion=j(action="SPEAK", message="안녕하세요")))
        closed = events_of(result, EventType.DISCUSSION_CLOSED)[0]
        self.assertEqual(closed.data["reason"], "ALL_ENDED_OR_EXHAUSTED")
        self.assertEqual(closed.data["steps"], 25)
        self.assertEqual(set(closed.data["speeches_used"].values()), {5})
        self.assertEqual(set(closed.data["opportunities"].values()), {5})

    def test_remaining_speeches_in_observation(self):
        result, agents = run(default=phased(discussion=j(action="SPEAK", message="hi")))
        day1 = [o for o in agents["P1"].observations if o["phase"] == "DISCUSSION" and o["day"] == 1]
        self.assertEqual([o["phase_context"]["remaining_speeches"] for o in day1], [5, 4, 3, 2, 1])

    def test_discussion_steps_never_exceed_40(self):
        for seed in range(40):
            agents = {p: RandomMockAgent(p, seed=seed * 10 + i, speak_weight=0.3, pass_weight=0.7, end_weight=0.0)
                      for i, p in enumerate(PLAYER_IDS)}
            result = run_match("m", agents, seed=seed)
            for closed in events_of(result, EventType.DISCUSSION_CLOSED):
                self.assertLessEqual(closed.data["steps"], 40)
                self.assertIn(closed.data["reason"], ("ALL_PASS", "ALL_ENDED_OR_EXHAUSTED", "MAX_STEPS"))


class VoteEngineTest(unittest.TestCase):
    def test_votes_are_independent_and_revealed_after_tally(self):
        result, agents = run()
        vote_obs = [agents[p].observations for p in PLAYER_IDS]
        day1_vote = [next(o for o in obs if o["phase"] == "VOTE") for obs in vote_obs]
        # 같은 라운드의 모든 투표자는 같은 공개 이력을 본다 (먼저 투표한 사람의 선택이 섞이지 않음)
        histories = {json.dumps(o["public_history"], sort_keys=True) for o in day1_vote}
        self.assertEqual(len(histories), 1)
        self.assertFalse(any(e["type"] == "VOTE_RESULT" for e in day1_vote[0]["public_history"]))
        # 개표 후에는 기권을 포함한 기명 결과가 공개된다
        next_obs = next(o for o in agents["P4"].observations if o["phase"] == "DISCUSSION" and o["day"] == 2)
        vr = [e for e in next_obs["public_history"] if e["type"] == "VOTE_RESULT"]
        self.assertEqual(len(vr), 1)
        self.assertEqual(vr[0]["data"]["ballots"]["P1"], {"choice": "ABSTAIN", "target": None})
        self.assertEqual(len(vr[0]["data"]["ballots"]), 5)

    def _tie_policy(self, round2):
        first = {"P1": vote("P4"), "P2": vote("P4"), "P3": vote("P5"), "P4": vote("P5"), "P5": ABSTAIN}

        def policy(o):
            pid = o["self"]["player_id"]
            if o["phase"] != "VOTE":
                return END if o["phase"] == "DISCUSSION" else PASS
            if o["day"] == 1 and o["phase_context"]["round"] == 1:
                return first[pid]
            if o["day"] == 1:
                return round2(pid)
            return ABSTAIN
        return policy

    def test_tie_triggers_single_revote_among_leaders(self):
        result, agents = run(default=self._tie_policy(lambda pid: vote("P4") if pid != "P4" else vote("P5")))
        r2 = next(o for o in agents["P1"].observations if o["phase"] == "VOTE" and o["phase_context"]["round"] == 2)
        self.assertEqual(r2["phase_context"]["revote_candidates"], ["P4", "P5"])
        self.assertEqual(r2["valid_targets"], ["P4", "P5"])
        # 1차 기명 기록은 재투표 때도 공개 이력에 남아 있다
        self.assertTrue(any(e["type"] == "VOTE_RESULT" and e["data"]["round"] == 1 for e in r2["public_history"]))
        p4_r2 = next(o for o in agents["P4"].observations if o["phase"] == "VOTE" and o["phase_context"]["round"] == 2)
        self.assertEqual(p4_r2["valid_targets"], ["P5"])
        elim = events_of(result, EventType.PLAYER_ELIMINATED)[0]
        self.assertEqual((elim.data["player_id"], elim.data["round"]), ("P4", 2))
        self.assertEqual(len([e for e in events_of(result, EventType.VOTE_RESULT) if e.day == 1]), 2)

    def test_revote_tie_means_no_elimination(self):
        r2 = {"P1": vote("P4"), "P2": vote("P5"), "P3": vote("P4"), "P4": vote("P5"), "P5": ABSTAIN}
        result, agents = run(default=self._tie_policy(lambda pid: r2[pid]))
        day1 = [e for e in result.events if e.day == 1]
        no_elim = [e for e in day1 if e.type is EventType.NO_ELIMINATION]
        self.assertEqual(no_elim[0].data["reason"], "REVOTE_TIE")
        self.assertFalse([e for e in day1 if e.type is EventType.PLAYER_ELIMINATED])
        later = next(o for o in agents["P2"].observations if o["day"] == 2)
        self.assertEqual(len([e for e in later["public_history"] if e["type"] == "VOTE_RESULT"]), 2)

    def test_revote_for_non_candidate_becomes_abstain(self):
        result, _ = run(default=self._tie_policy(lambda pid: vote("P1") if pid != "P1" else vote("P2")))
        day1 = [e for e in result.events if e.day == 1]
        r2 = [e for e in day1 if e.type is EventType.VOTE_RESULT][1]
        self.assertEqual(r2.data["counts"], {})
        self.assertEqual(r2.data["abstentions"], 5)
        self.assertEqual([e for e in day1 if e.type is EventType.NO_ELIMINATION][0].data["reason"], "NO_VALID_VOTES")
        errors = {e.data["validation"]["error_type"] for e in day1
                  if e.type is EventType.AGENT_ACTION and e.data["context"].get("round") == 2}
        self.assertEqual(errors, {"NOT_A_REVOTE_CANDIDATE"})

    def test_all_abstain_no_revote(self):
        result, _ = run()
        day1 = [e for e in result.events if e.day == 1]
        self.assertEqual(len([e for e in day1 if e.type is EventType.VOTE_RESULT]), 1)
        self.assertEqual([e for e in day1 if e.type is EventType.NO_ELIMINATION][0].data["reason"], "NO_VALID_VOTES")


class NightEngineTest(unittest.TestCase):
    def test_doctor_consecutive_self_protect(self):
        mafia = phased(night=night_target("P3"))
        doctor = phased(night=night_target("P3"))
        result, agents = run({"P1": mafia, "P3": doctor})
        self.assertIs(result.winner, Winner.DRAW)
        for e in events_of(result, EventType.NIGHT_RESULT):
            self.assertEqual(e.data["deaths"], [])
        records = [e for e in events_of(result, EventType.NIGHT_ACTION_RECORD) if e.visibility.player_id == "P3"]
        self.assertEqual(len(records), 6)
        for r in records:  # 보호 성공 여부를 의사에게 알리지 않는다
            self.assertEqual(set(r.data), {"night", "action", "target"})

    def test_police_killed_gets_no_result(self):
        result, _ = run({"P1": phased(night=night_target("P2")), "P2": phased(night=night_target("P1"))})
        res = events_of(result, EventType.NIGHT_RESOLUTION)[0]
        self.assertEqual(res.data["killed"], "P2")
        self.assertEqual(res.data["investigate_result"], "MAFIA")  # 서버에는 기록
        self.assertFalse(res.data["police_result_delivered"])
        self.assertFalse([e for e in result.events if e.visibility.player_id == "P2" and e.type is EventType.NIGHT_ACTION_RECORD])

    def test_police_result_only_to_police(self):
        result, agents = run({"P1": phased(night=night_target("P4")), "P2": phased(night=night_target("P1"))})
        p2_day2 = next(o for o in agents["P2"].observations if o["day"] == 2)
        self.assertIn({"day": 1, "phase": "NIGHT", "type": "NIGHT_ACTION_RECORD",
                       "data": {"night": 1, "action": "INVESTIGATE", "target": "P1", "result": "MAFIA"}},
                      p2_day2["private_history"])
        for pid in ("P1", "P3", "P5"):
            obs = next(o for o in agents[pid].observations if o["day"] == 2)
            self.assertNotIn('"result"', json.dumps(obs))

    def test_no_death_public_result_identical_for_pass_and_block(self):
        _, a = run({"P1": phased(night=PASS)})
        _, b = run({"P1": phased(night=night_target("P4")), "P3": phased(night=night_target("P4"))})
        obs_a = next(o for o in a["P4"].observations if o["day"] == 2)
        obs_b = next(o for o in b["P4"].observations if o["day"] == 2)
        self.assertEqual(obs_a["public_history"], obs_b["public_history"])
        night = [e for e in obs_a["public_history"] if e["type"] == "NIGHT_RESULT"][0]
        self.assertEqual(night["data"], {"night": 1, "deaths": []})

    def test_citizens_never_called_at_night(self):
        _, agents = run()
        for pid in ("P4", "P5"):
            self.assertFalse([o for o in agents[pid].observations if o["phase"] == "NIGHT"])

    def test_dead_role_not_called_and_not_revealed(self):
        # 1일차 투표로 의사(P3) 탈락 → 이후 밤에 의사 호출 없음, 공개 이력은 의사 생존 여부와 무관한 형태
        voter = phased(vote=lambda o: vote("P3") if o["self"]["player_id"] != "P3" else vote("P1"))
        result, agents = run(default=voter)
        self.assertFalse([o for o in agents["P3"].observations if o["phase"] == "NIGHT"])
        elim = events_of(result, EventType.PLAYER_ELIMINATED)[0]
        self.assertEqual(elim.data, {"player_id": "P3", "cause": "VOTE", "round": 1})


class FallbackAndFailureTest(unittest.TestCase):
    def test_invalid_output_falls_back_without_retry(self):
        calls = {"n": 0}

        def garbage(o):
            calls["n"] += 1
            return "저는 P2를 의심합니다."

        result, _ = run({"P4": garbage})
        p4_actions = [e for e in events_of(result, EventType.AGENT_ACTION) if e.data["player_id"] == "P4"]
        self.assertEqual(len(p4_actions), calls["n"])  # 기회마다 정확히 한 번 호출
        for e in p4_actions:
            v = e.data["validation"]
            self.assertFalse(v["valid"])
            self.assertEqual(v["error_type"], "JSON_PARSE_ERROR")
            self.assertEqual(e.data["raw_output"], "저는 P2를 의심합니다.")
            expected = "ABSTAIN" if e.phase.value == "VOTE" else "PASS"
            self.assertEqual(v["applied"], {"action": expected})
        # 공개 이벤트에는 적용된 PASS만 남고 오류 사실은 남지 않는다
        p4_public = [e for e in result.events if e.visibility.scope is Scope.PUBLIC and e.data.get("player_id") == "P4"]
        self.assertTrue(all(e.type is EventType.PLAYER_PASSED for e in p4_public))
        self.assertIs(result.status, MatchStatus.COMPLETED)

    def test_system_failure_aborts_match_and_is_distinct(self):
        def broken(o):
            if o["phase"] == "VOTE":
                raise AgentSystemError("CUDA out of memory")
            return END

        result, _ = run({"P2": broken})
        self.assertIs(result.status, MatchStatus.ABORTED)
        self.assertIsNone(result.winner)
        aborted = events_of(result, EventType.MATCH_ABORTED)[0]
        self.assertEqual(aborted.data["error_class"], "AgentSystemError")
        self.assertEqual(aborted.data["player_id"], "P2")
        self.assertEqual(aborted.data["phase"], "VOTE")
        self.assertEqual(result.summary()["invalid_outputs"], 0)
        self.assertFalse(events_of(result, EventType.MATCH_END, Scope.PUBLIC))


class InformationBoundaryTest(unittest.TestCase):
    def _walk(self, obj, key):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == key:
                    yield v
                yield from self._walk(v, key)
        elif isinstance(obj, list):
            for v in obj:
                yield from self._walk(v, key)

    def test_observations_never_leak_private_information(self):
        checked = 0
        for seed in range(30):
            agents = {
                p: PolicyAgent(f"a-{p}", RandomMockAgent(p, seed=seed * 10 + i, invalid_rate=0.05).act)
                for i, p in enumerate(PLAYER_IDS)
            }
            result = run_match(f"m{seed}", agents, seed=seed)
            roles = {p: r.value for p, r in result.roles.items()}
            for pid, agent in agents.items():
                for obs in agent.observations:
                    checked += 1
                    self.assertEqual(obs["self"]["player_id"], pid)
                    self.assertEqual(obs["self"]["role"], roles[pid])
                    self.assertIn(pid, obs["alive_players"])  # 죽은 Agent는 호출되지 않는다
                    for e in obs["public_history"]:
                        self.assertIn(e["type"], PUBLIC_TYPES)
                        self.assertNotIn("seq", e)
                        self.assertNotIn("ts", e)
                    for e in obs["private_history"]:
                        self.assertIn(e["type"], PRIVATE_TYPES)
                    # 'role' 값은 자기 역할 하나뿐
                    self.assertEqual(set(self._walk(obs, "role")), {roles[pid]})
                    self.assertEqual(set(self._walk(obs, "faction")), {Role(roles[pid]).faction.value})
                    text = json.dumps(obs, ensure_ascii=False)
                    for forbidden in ("raw_output", "validation", "error_type", "attack_target",
                                      "protect_target", "investigate_result", "latency_ms"):
                        self.assertNotIn(forbidden, text)
                    if roles[pid] != "POLICE":
                        self.assertEqual(list(self._walk(obs, "result")), [])
        self.assertGreater(checked, 500)

    def test_next_match_starts_with_clean_memory(self):
        agents = make_agents()
        run_match("m1", agents, seed=1, roles=FIXED_ROLES)
        run_match("m2", agents, seed=2)
        first = agents["P1"].observations[0]
        self.assertEqual(first["match_id"], "m2")
        # 1경기(6일 진행)의 기록은 하나도 없고, 2경기 1일차 토론 시작 부분만 보인다
        self.assertTrue(all(e["day"] == 1 for e in first["public_history"]))
        self.assertEqual([e["type"] for e in first["public_history"][:2]], ["MATCH_START", "PHASE_START"])
        self.assertTrue(set(e["type"] for e in first["public_history"][2:])
                        <= {"SPEECH", "PLAYER_PASSED", "PLAYER_ENDED_DISCUSSION"})
        self.assertEqual([e["type"] for e in first["private_history"]], ["ROLE_ASSIGNED"])


class MockMatchTest(unittest.TestCase):
    def _agents(self, seed, invalid_rate=0.1):
        return {p: RandomMockAgent(f"mock-{p}", seed=seed * 10 + i, invalid_rate=invalid_rate)
                for i, p in enumerate(PLAYER_IDS)}

    def test_many_mock_matches_complete(self):
        outcomes = set()
        for seed in range(200):
            result = run_match(f"m{seed}", self._agents(seed), seed=seed)
            self.assertIs(result.status, MatchStatus.COMPLETED)
            self.assertIn(result.winner, (Winner.CITIZEN_WIN, Winner.MAFIA_WIN, Winner.DRAW))
            self.assertLessEqual(result.final_day, 6)
            if result.winner is Winner.DRAW:
                self.assertEqual(result.final_day, 6)
            outcomes.add(result.winner)
        # 무작위 Mock은 대개 6일 전에 승부가 난다. DRAW는 FlowTest의 시나리오로 따로 검증한다.
        self.assertTrue({Winner.CITIZEN_WIN, Winner.MAFIA_WIN} <= outcomes)

    def test_same_seed_is_reproducible(self):
        a = run_match("m", self._agents(5), seed=5)
        b = run_match("m", self._agents(5), seed=5)
        self.assertEqual(comparable(a.events), comparable(b.events))
        c = run_match("m", self._agents(6), seed=6)
        self.assertNotEqual(comparable(a.events), comparable(c.events))

    def test_jsonl_log_roundtrip(self):
        import tempfile
        from pathlib import Path

        result = run_match("m", self._agents(3), seed=3)
        with tempfile.TemporaryDirectory() as d:
            path = result.write_jsonl(Path(d) / "logs" / "m.jsonl")
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(result.events))
        first, last = json.loads(lines[0]), json.loads(lines[-1])
        self.assertEqual(first["type"], "MATCH_SETUP")
        self.assertEqual(first["data"]["seed"], 3)
        self.assertEqual((last["type"], last["visibility"]["scope"]), ("MATCH_END", "SERVER"))
        self.assertTrue(all("visibility" in json.loads(line) for line in lines))


if __name__ == "__main__":
    unittest.main()
