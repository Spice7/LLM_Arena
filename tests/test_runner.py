"""Model Runner 인터페이스·LLM Agent 테스트 (GPU·ML 라이브러리 없이 ScriptedRunner 사용)."""

import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import FIXED_ROLES

from llm_arena.engine import run_match
from llm_arena.events import EventType
from llm_arena.hf_runner import HFRunnerConfig
from llm_arena.llm_setup import agents_by_slot
from llm_arena.poc import run_poc, sample_observations
from llm_arena.prompt import PROMPT_VERSION, extract_state
from llm_arena.roles import MatchStatus
from llm_arena.rotation import ADAPTER_SLOTS, run_rotation_set
from llm_arena.rules import PLAYER_IDS
from llm_arena.runner import ContextLengthExceeded, GenerationConfig, LLMAgent, ScriptedRunner

ROOT = Path(__file__).resolve().parent.parent


def first_choice(adapter, messages):
    """프롬프트의 game_state를 읽어 규칙상 가능한 첫 행동을 고르는 가짜 모델."""
    state = extract_state(messages[-1]["content"])
    allowed = state["allowed_actions"]
    targets = state["valid_targets"]
    if state["phase"] == "DISCUSSION":
        if state["phase_context"]["remaining_speeches"] >= 4:
            return json.dumps({"action": "SPEAK", "message": f"{adapter} 슬롯입니다."}, ensure_ascii=False)
        return '{"action":"END"}'
    if state["phase"] == "VOTE":
        return json.dumps({"action": "VOTE", "target": targets[-1]})
    ability = next(a for a in allowed if a != "PASS")
    return json.dumps({"action": ability, "target": targets[0]})


class LLMAgentTest(unittest.TestCase):
    def test_full_match_with_llm_agents(self):
        runner = ScriptedRunner(first_choice)
        slots = agents_by_slot(runner, {s: None for s in ADAPTER_SLOTS})
        agents = {pid: slots[s] for pid, s in zip(PLAYER_IDS, ADAPTER_SLOTS)}
        result = run_match("m-llm", agents, seed=1, roles=FIXED_ROLES)
        self.assertIs(result.status, MatchStatus.COMPLETED)
        actions = [e for e in result.events if e.type is EventType.AGENT_ACTION]
        self.assertEqual(len(actions), len(runner.calls))
        for e in actions:
            gen = e.data["generation"]
            self.assertEqual(gen["prompt_version"], PROMPT_VERSION)
            self.assertIn(gen["adapter"], ADAPTER_SLOTS)
            self.assertTrue(e.data["validation"]["valid"], e.data["raw_output"])
        # Agent마다 자기 Adapter로 호출된다
        p3_calls = {a for a, msgs in runner.calls if extract_state(msgs[-1]["content"])["self"]["player_id"] == "P3"}
        self.assertEqual(p3_calls, {"C"})
        self.assertEqual(slots["A"].agent_id, "A:base")

    def test_each_call_gets_fresh_system_and_user_messages(self):
        runner = ScriptedRunner(first_choice)
        slots = agents_by_slot(runner, {s: None for s in ADAPTER_SLOTS})
        run_match("m", {pid: slots[s] for pid, s in zip(PLAYER_IDS, ADAPTER_SLOTS)}, seed=2, roles=FIXED_ROLES)
        self.assertTrue(all([m["role"] for m in msgs] == ["system", "user"] for _, msgs in runner.calls))

    def test_runner_exception_aborts_match(self):
        def oom(adapter, messages):
            raise MemoryError("CUDA out of memory (simulated)")

        runner = ScriptedRunner(oom)
        slots = agents_by_slot(runner, {s: None for s in ADAPTER_SLOTS})
        result = run_match("m", {pid: slots[s] for pid, s in zip(PLAYER_IDS, ADAPTER_SLOTS)}, seed=1)
        self.assertIs(result.status, MatchStatus.ABORTED)
        self.assertEqual(result.error["error_class"], "MemoryError")
        self.assertIsNone(result.winner)

    def test_context_length_exceeded_is_system_failure(self):
        def too_long(adapter, messages):
            raise ContextLengthExceeded("input 99999 tokens > max 8192")

        runner = ScriptedRunner(too_long)
        agents = {pid: LLMAgent(pid, runner, adapter=None) for pid in PLAYER_IDS}
        result = run_match("m", agents, seed=1)
        self.assertIs(result.status, MatchStatus.ABORTED)
        self.assertEqual(result.error["error_class"], "ContextLengthExceeded")

    def test_rotation_with_llm_agents(self):
        runner = ScriptedRunner(first_choice)
        with tempfile.TemporaryDirectory() as d:
            res = run_rotation_set("s-llm", agents_by_slot(runner, {s: None for s in ADAPTER_SLOTS}), seed=1, log_dir=d)
        self.assertEqual(len(res.matches), 5)
        self.assertTrue(all(m.status is MatchStatus.COMPLETED for m in res.matches))
        self.assertTrue(all(a["invalid_outputs"] == 0 for a in res.summary["adapters"].values()))


class ConfigTest(unittest.TestCase):
    def test_example_configs_parse(self):
        for name in ("llm.base.json", "llm.dummy.json", "llm.trained.json"):
            cfg = HFRunnerConfig.from_json(ROOT / "configs" / name)
            self.assertEqual(cfg.model_id, "google/gemma-4-E4B-it")
            self.assertTrue(cfg.load_in_4bit)
            self.assertEqual(sorted(cfg.adapters), list(ADAPTER_SLOTS))
            self.assertEqual(cfg.generation, GenerationConfig())
            self.assertFalse(cfg.generation.enable_thinking)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            HFRunnerConfig.from_dict({"model_id": "x", "adapterz": {}})

    def test_max_memory_keys(self):
        cfg = HFRunnerConfig.from_dict({"max_memory": {"0": "7GiB", "cpu": "24GiB"}})
        self.assertEqual(cfg.max_memory, {0: "7GiB", "cpu": "24GiB"})

    def test_peft_adapter_names_do_not_collide_with_lora_keys(self):
        from llm_arena.hf_runner import peft_name

        names = [peft_name(s) for s in ADAPTER_SLOTS]
        self.assertEqual(len(set(names)), 5)
        for n in names:
            self.assertNotIn(n, ("A", "B", "default"))
            self.assertTrue(n.islower())

    def test_inference_defaults_offload_and_bf16_lora(self):
        cfg = HFRunnerConfig.from_json(ROOT / "configs" / "llm.trained.json")
        self.assertTrue(cfg.offload_per_layer_embeddings)
        self.assertEqual(cfg.lora_dtype, "bfloat16")

    def test_default_sampling_matches_gemma4_recommendation(self):
        g = GenerationConfig()
        self.assertEqual((g.temperature, g.top_p, g.top_k), (1.0, 0.95, 64))


class PocTest(unittest.TestCase):
    def test_sample_observations_cover_phases(self):
        names = [n for n, _ in sample_observations()]
        self.assertEqual(names, ["discussion_day1", "discussion_later", "vote", "night_mafia", "night_police", "night_doctor"])

    def test_poc_report_with_scripted_runner(self):
        runner = ScriptedRunner(first_choice)
        report = run_poc(runner, log=lambda *_: None)
        self.assertEqual(report["summary"]["calls"], 6 * 6)  # BASE + A~E, 샘플 6개
        self.assertEqual(report["summary"]["valid_rate"], 1.0)
        self.assertEqual({c["adapter"] for c in report["calls"]}, {"BASE", *ADAPTER_SLOTS})


if __name__ == "__main__":
    unittest.main()
