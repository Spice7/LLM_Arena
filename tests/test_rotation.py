import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tests.helpers import FIXED_ROLES, make_agents, phased, vote, j

from llm_arena.agents import PolicyAgent, RandomMockAgent
from llm_arena.engine import run_match
from llm_arena.evaluation import load_jsonl, player_rows, summarize_matches
from llm_arena.roles import MatchStatus, Role
from llm_arena.rotation import (
    ADAPTER_SLOTS, ROTATION, roles_for_match, run_rotation_set, validate_rotation,
)


def mock_slots(seed=0, invalid_rate=0.0):
    return {s: RandomMockAgent(f"adapter-{s}", seed=seed * 10 + i, invalid_rate=invalid_rate)
            for i, s in enumerate(ADAPTER_SLOTS)}


class RotationTableTest(unittest.TestCase):
    def test_spec_table_is_valid(self):
        validate_rotation(ROTATION)

    def test_each_adapter_plays_each_special_role_once(self):
        for col, slot in enumerate(ADAPTER_SLOTS):
            roles = Counter(row[col] for row in ROTATION)
            self.assertEqual(roles, Counter({Role.MAFIA: 1, Role.POLICE: 1, Role.DOCTOR: 1, Role.CITIZEN: 2}), slot)

    def test_invalid_tables_rejected(self):
        bad_row = [list(r) for r in ROTATION]
        bad_row[0][3] = Role.MAFIA  # 1경기 마피아 2명
        with self.assertRaises(ValueError):
            validate_rotation(bad_row)
        swapped = [list(r) for r in ROTATION]
        swapped[0], swapped[1] = list(ROTATION[0]), list(ROTATION[0])  # A가 마피아 2번
        with self.assertRaises(ValueError):
            validate_rotation(swapped)

    def test_roles_for_match_follow_table(self):
        self.assertEqual(roles_for_match(0)["P1"], Role.MAFIA)
        self.assertEqual(roles_for_match(4)["P5"], Role.MAFIA)


class RotationRunTest(unittest.TestCase):
    def test_full_set_runs_and_saves_logs(self):
        with tempfile.TemporaryDirectory() as d:
            res = run_rotation_set("s001", mock_slots(1, invalid_rate=0.05), seed=7, log_dir=d)
            files = sorted(p.name for p in Path(d).iterdir())
            self.assertEqual(files, [f"s001-m{i}.jsonl" for i in range(1, 6)] + ["summary.json"])
            summary = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
            # 저장된 로그만으로 다시 계산해도 같은 요약
            recomputed = summarize_matches([load_jsonl(Path(d) / f"s001-m{i}.jsonl") for i in range(1, 6)], set_id="s001")
            self.assertEqual(json.loads(json.dumps(recomputed, ensure_ascii=False)), summary)
        self.assertEqual(len(res.matches), 5)
        for i, m in enumerate(res.matches):
            self.assertIs(m.status, MatchStatus.COMPLETED)
            self.assertEqual(m.match_id, f"s001-m{i + 1}")
            self.assertEqual({p: r for p, r in m.roles.items()}, roles_for_match(i))
        adapters = res.summary["adapters"]
        self.assertEqual(sorted(adapters), list(ADAPTER_SLOTS))
        for slot, a in adapters.items():
            self.assertEqual(a["matches"], 5)
            self.assertEqual(a["wins"] + a["losses"] + a["draws"] + a["aborted"], 5)
            self.assertEqual(sorted(a["by_role"]), ["CITIZEN", "DOCTOR", "MAFIA", "POLICE"])
        self.assertEqual(sum(res.summary["match_outcomes"].values()), 5)

    def test_memory_reset_between_matches(self):
        recorded = {s: PolicyAgent(f"adapter-{s}", RandomMockAgent(s, seed=i).act) for i, s in enumerate(ADAPTER_SLOTS)}
        res = run_rotation_set("s2", recorded, seed=3)
        self.assertEqual(len(res.matches), 5)
        for agent in recorded.values():
            # begin_match가 매 경기 기록을 비우므로 남은 Observation은 마지막 경기 것뿐이다
            self.assertTrue(agent.observations)
            self.assertTrue(all(o["match_id"] == "s2-m5" for o in agent.observations))
            first = agent.observations[0]
            self.assertTrue(all(e["day"] == 1 for e in first["public_history"]))

    def test_same_seed_same_set(self):
        a = run_rotation_set("s", mock_slots(2), seed=11)
        b = run_rotation_set("s", mock_slots(2), seed=11)
        strip = lambda s: [{k: v for k, v in r.items() if k != "latency_ms"} for r in s["rows"]]  # noqa: E731
        self.assertEqual(strip(a.summary), strip(b.summary))


class EvaluationTest(unittest.TestCase):
    def test_metrics_from_scripted_match(self):
        # 1일차: 시민 둘 + 경찰이 마피아(P1)에게 투표 → 시민 승리
        voter = phased(vote=lambda o: vote("P1") if o["self"]["player_id"] in ("P2", "P4", "P5") else j(action="ABSTAIN"))
        result = run_match("m-eval", make_agents(default=voter), seed=1, roles=FIXED_ROLES)
        rows = {r["player_id"]: r for r in player_rows([e.to_dict() for e in result.events])}
        self.assertEqual(rows["P1"]["outcome"], "LOSS")
        self.assertEqual(rows["P4"]["outcome"], "WIN")
        self.assertEqual(rows["P1"]["death_cause"], "VOTE")
        self.assertEqual(rows["P4"]["votes_for_mafia"], 1)
        self.assertEqual(rows["P3"]["abstains"], 1)

    def test_draw_and_aborted_counted_separately(self):
        draw = run_match("m-draw", make_agents(), seed=1, roles=FIXED_ROLES)

        def boom(o):
            raise RuntimeError("model server down")

        aborted = run_match("m-ab", make_agents({"P3": boom}), seed=1, roles=FIXED_ROLES)
        s = summarize_matches([[e.to_dict() for e in draw.events], [e.to_dict() for e in aborted.events]])
        self.assertEqual(s["match_outcomes"], {"CITIZEN_WIN": 0, "MAFIA_WIN": 0, "DRAW": 1, "ABORTED": 1})
        a = s["adapters"]["agent-P1"]
        self.assertEqual((a["wins"], a["losses"], a["draws"], a["aborted"]), (0, 0, 1, 1))

    def test_night_metrics(self):
        mafia = phased(night=lambda o: j(action="ATTACK", target="P4"))
        doctor = phased(night=lambda o: j(action="PROTECT", target="P4"))
        police = phased(night=lambda o: j(action="INVESTIGATE", target="P1"))
        result = run_match("m-n", make_agents({"P1": mafia, "P2": police, "P3": doctor}), seed=1, roles=FIXED_ROLES)
        rows = {r["player_id"]: r for r in player_rows([e.to_dict() for e in result.events])}
        self.assertEqual(rows["P1"]["attacks"], 6)
        self.assertEqual(rows["P1"]["kills"], 0)
        self.assertEqual(rows["P3"]["saves"], 6)
        self.assertEqual(rows["P2"]["mafia_found"], 6)


if __name__ == "__main__":
    unittest.main()
