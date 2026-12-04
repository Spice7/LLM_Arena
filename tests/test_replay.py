import json
import tempfile
import unittest
from pathlib import Path

from llm_arena.agents import RandomMockAgent
from llm_arena.engine import run_match
from llm_arena.replay import ReplayTurn, replay_file, speech_problem
from llm_arena.roles import Role
from llm_arena.synth.agent import SynthAgent


class ReplayTest(unittest.TestCase):
    def _run(self, g, roles=None):
        d = Path(tempfile.mkdtemp())
        agents = {f"P{i}": SynthAgent(f"S:{i}", "logical", seed=g * 7 + i) if i % 2
                  else RandomMockAgent("E:base", seed=g + i) for i in range(1, 6)}
        run_match(f"m{g}", agents, seed=100 + g, roles=roles, log_path=d / "m.jsonl")
        return agents, replay_file(d / "m.jsonl")

    def test_replay_reconstructs_observations(self):
        for g in range(8):
            agents, r = self._run(g)
            self.assertTrue(r.ok, r.reason)
            for pid, agent in agents.items():
                if not isinstance(agent, SynthAgent):
                    continue
                mine = [(t.observation, t.raw_output) for t in r.turns if t.player_id == pid]
                self.assertEqual(len(mine), len(agent.records))
                for (o1, out1), (o2, out2) in zip(mine, agent.records):
                    self.assertEqual(o1, json.loads(json.dumps(o2)))
                    self.assertEqual(out1, out2)

    def test_replay_with_given_roles(self):
        roles = {"P1": Role.CITIZEN, "P2": Role.MAFIA, "P3": Role.POLICE, "P4": Role.DOCTOR, "P5": Role.CITIZEN}
        _, r = self._run(3, roles=roles)
        self.assertTrue(r.ok, r.reason)

    def test_tampered_log_is_rejected(self):
        d = Path(tempfile.mkdtemp())
        agents = {f"P{i}": RandomMockAgent("E:base", seed=i) for i in range(1, 6)}
        run_match("m", agents, seed=5, log_path=d / "m.jsonl")
        lines = (d / "m.jsonl").read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            e = json.loads(line)
            if e["type"] == "PHASE_STARTED" or e["type"] == "SPEECH":
                e["day"] += 7
                lines[i] = json.dumps(e)
                break
        (d / "m.jsonl").write_text("\n".join(lines), encoding="utf-8")
        self.assertFalse(replay_file(d / "m.jsonl").ok)


def _turn(msg, day=1, me="P5", alive=None):
    obs = {"day": day, "phase": "DISCUSSION", "self": {"player_id": me, "role": "CITIZEN"},
           "players": ["P1", "P2", "P3", "P4", "P5"], "alive_players": alive or ["P1", "P2", "P3", "P4", "P5"]}
    return ReplayTurn("m", me, "E", "E:base", "CITIZEN", obs, json.dumps({"action": "SPEAK", "message": msg}),
                      True, {"action": "SPEAK", "message": msg})


class SpeechFilterTest(unittest.TestCase):
    def test_accepts_plain_reasoning(self):
        self.assertIsNone(speech_problem(_turn("P2님이 아까부터 말을 아끼시는 게 조금 신경 쓰입니다. 이유를 듣고 싶어요.")))

    def test_rejects(self):
        cases = {
            "role_claim": "저는 경찰입니다. P2님이 수상해 보여요, 다들 믿어주세요.",
            "night_on_day1": "어젯밤에 아무도 죽지 않았네요. P3님은 어떻게 생각하세요?",
            "unknown_player": "P7님이 수상합니다. 다들 어떻게 생각하시나요?",
            "mentions_self": "P5님이 수상하다는 말이 있는데 저는 아닙니다 정말로요.",
            "format_junk": "```json {\"action\": \"SPEAK\"}``` 이런 형식으로 말해야 하나요?",
            "too_short": "글쎄요.",
            "no_target": "아직 정보가 부족하니 다들 근거를 말씀해 주시면 좋겠습니다.",
            "passive": "P2님 말씀도 일리가 있지만 저는 중립을 지키며 관망하겠습니다.",
        }
        for why, msg in cases.items():
            self.assertEqual(speech_problem(_turn(msg)), why, msg)
        self.assertEqual(speech_problem(_turn("P3님을 의심합니다. 어제 투표가 이상했어요.", day=2,
                                              alive=["P1", "P2", "P4", "P5"])), "targets_dead")


if __name__ == "__main__":
    unittest.main()
