"""연속 세트 실행: 이어서 실행, 시간 상한, 누적 집계."""

import json
import tempfile
import unittest
from pathlib import Path

from llm_arena.agents import RandomMockAgent
from llm_arena.batch import aggregate_dirs, format_aggregate, run_many
from llm_arena.rotation import ADAPTER_SLOTS


def slots():
    return {s: RandomMockAgent(f"mock-{s}", seed=i) for i, s in enumerate(ADAPTER_SLOTS)}


class FakeClock:
    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


class BatchTest(unittest.TestCase):
    def test_runs_sets_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            agg = run_many(slots(), [2, 3], log_root=d, prefix="b", log=lambda *_: None)
            self.assertEqual(agg["set_count"], 2)
            self.assertEqual(agg["match_count"], 10)
            for a in agg["adapters"].values():
                self.assertEqual(a["matches"], 10)
                self.assertEqual(a["wins"] + a["losses"] + a["draws"] + a["aborted"], 10)
            self.assertTrue((Path(d) / "b" / "aggregate.txt").exists())
            again = run_many(slots(), [2, 3, 4], log_root=d, prefix="b", log=lambda *_: None)
            self.assertEqual(again["run"]["skipped"], ["b-seed002", "b-seed003"])
            self.assertEqual(again["run"]["done"], ["b-seed004"])
            self.assertEqual(again["match_count"], 15)

    def test_time_limit_stops_before_overrun(self):
        with tempfile.TemporaryDirectory() as d:
            # 시계 호출마다 0.4시간 경과 → 첫 세트 뒤 다음 세트는 상한(1시간)을 넘길 것으로 판단
            agg = run_many(slots(), [1, 2, 3], log_root=d, prefix="t", max_hours=1.0,
                           clock=FakeClock(0.4 * 3600), log=lambda *_: None)
            self.assertEqual(agg["run"]["done"], ["t-seed001"])
            self.assertIn("시간 상한", agg["run"]["stopped_reason"])

    def test_include_existing_sets_in_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            run_many(slots(), [5], log_root=d, prefix="old", log=lambda *_: None)
            agg = run_many(slots(), [6], log_root=d, prefix="new", include_dirs=[Path(d) / "old" / "old-seed005"],
                           log=lambda *_: None)
            self.assertEqual(agg["set_count"], 2)
            text = format_aggregate(agg)
            self.assertIn("경기 10개", text)
            self.assertEqual(json.loads((Path(d) / "new" / "aggregate.json").read_text(encoding="utf-8"))["match_count"], 10)

    def test_aggregate_ignores_dirs_without_summary(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(aggregate_dirs([d])["match_count"], 0)


if __name__ == "__main__":
    unittest.main()
