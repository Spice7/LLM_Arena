"""합성 데이터 생성기 테스트: 규칙 준수, 실제 프롬프트와 같은 입력, 사실 일치, 정보 경계."""

import copy
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from llm_arena.engine import run_match
from llm_arena.prompt import SYSTEM_PROMPT, extract_state
from llm_arena.rules import MAX_MESSAGE_LENGTH, PLAYER_IDS
from llm_arena.synth.agent import STYLES, SynthAgent
from llm_arena.synth.dataset import build, quotas, write
from llm_arena.synth.facts import extract, parse_claim, parse_mentions
from llm_arena.validator import context_from_observation, validate

import os

PER_STYLE = int(os.environ.get("SYNTH_TEST_PER_STYLE", "80"))  # 전체 크기 검사: SYNTH_TEST_PER_STYLE=600
_CACHE = {}


def small_build(seed=1):
    if seed not in _CACHE:
        _CACHE[seed] = build(per_style=PER_STYLE, val_ratio=0.1, seed=seed)
    return _CACHE[seed]


def all_examples(result):
    return [e for st in STYLES for e in result.examples[st]]


class FactsParserTest(unittest.TestCase):
    def test_question_is_neutral(self):
        self.assertEqual(parse_mentions(1, "P1", "P3님, 지금 누구를 가장 의심하고 계신가요?"), [])

    def test_suspect_and_trust(self):
        ms = parse_mentions(1, "P1", "P3님이 제일 수상합니다. 저는 P2님을 믿습니다.")
        self.assertEqual({(m.target, m.suspect) for m in ms}, {("P3", True), ("P2", False)})

    def test_source_of_information_is_not_suspected(self):
        ms = parse_mentions(1, "P1", "P2님의 지적에 동의합니다. P4님을 의심할 근거가 쌓이고 있습니다.")
        self.assertEqual({(m.target, m.suspect) for m in ms}, {("P4", True)})

    def test_police_claim_parse(self):
        c = parse_claim(2, "P2", "제가 경찰입니다. 1일차 밤에 P1님을 조사했는데 마피아였습니다.")
        self.assertEqual((c.claimer, c.night, c.target, c.is_mafia), ("P2", 1, "P1", True))


class SynthAgentTest(unittest.TestCase):
    def test_every_decision_in_games_is_valid(self):
        for g in range(40):
            agents = {p: SynthAgent(p, STYLES[(g + i) % 4], seed=g * 10 + i) for i, p in enumerate(PLAYER_IDS)}
            run_match(f"g{g}", agents, seed=g)
            for a in agents.values():
                for obs, out in a.records:
                    v = validate(out, context_from_observation(obs))
                    self.assertTrue(v.valid, f"{out} → {v.error_type}")

    def test_decision_depends_only_on_observation(self):
        """같은 Observation과 같은 난수 상태면 같은 출력 — 엔진 내부 상태를 보지 않는다."""
        agents = {p: SynthAgent(p, STYLES[i % 4], seed=i) for i, p in enumerate(PLAYER_IDS)}
        run_match("m", agents, seed=3)
        for a in agents.values():
            for obs, _ in a.records[:10]:
                outs = {SynthAgent("x", a.style, seed=99).act(copy.deepcopy(obs)) for _ in range(3)}
                self.assertEqual(len(outs), 1)

    def test_aggressive_never_abstains(self):
        outs = []
        for g in range(30):
            agents = {p: SynthAgent(p, "aggressive", seed=g * 10 + i) for i, p in enumerate(PLAYER_IDS)}
            run_match(f"g{g}", agents, seed=g)
            outs += [json.loads(o)["action"] for a in agents.values() for obs, o in a.records if obs["phase"] == "VOTE"]
        self.assertNotIn("ABSTAIN", outs)


class DatasetTest(unittest.TestCase):
    def test_quotas_and_roles(self):
        res = small_build()
        n_val = int(round(PER_STYLE * 0.1))
        for st in STYLES:
            exs = res.examples[st]
            self.assertEqual(len(exs), PER_STYLE)
            for split, total in (("train", PER_STYLE - n_val), ("val", n_val)):
                got = Counter(e.category for e in exs if e.split == split)
                self.assertEqual(dict(got), {k: v for k, v in quotas(total).items() if v})
            roles = {e.observation["self"]["role"] for e in exs}
            self.assertTrue(roles <= {"MAFIA", "CITIZEN"})
            for e in exs:
                if e.category == "night":
                    self.assertEqual(e.observation["self"]["role"], "MAFIA")
                    self.assertIn(json.loads(e.output)["action"], ("ATTACK", "PASS"))

    def test_train_val_split_by_match(self):
        res = small_build()
        train = {e.match_id for e in all_examples(res) if e.split == "train"}
        val = {e.match_id for e in all_examples(res) if e.split == "val"}
        self.assertTrue(val)
        self.assertEqual(train & val, set())

    def test_records_match_inference_prompt(self):
        res = small_build()
        for e in all_examples(res)[:120]:
            rec = e.to_record()
            msgs = rec["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
            self.assertEqual(msgs[0]["content"], SYSTEM_PROMPT)
            self.assertEqual(extract_state(msgs[1]["content"]), e.observation)
            v = validate(msgs[2]["content"], context_from_observation(e.observation))
            self.assertTrue(v.valid)
            self.assertEqual(json.loads(msgs[2]["content"]), v.applied.to_dict())  # 추가 키 없음

    def test_messages_well_formed(self):
        res = small_build()
        broken = re.compile(r"님(를|가|는|와|로)(?![가-힣])")
        repeats = Counter()
        for e in all_examples(res):
            msg = json.loads(e.output).get("message")
            if msg is None:
                continue
            self.assertTrue(msg.strip())
            self.assertLessEqual(len(msg), MAX_MESSAGE_LENGTH)
            self.assertIsNone(broken.search(msg), msg)
            self.assertNotIn("{", msg)
            repeats[(e.style, msg)] += 1
        self.assertLessEqual(max(repeats.values()), 3)

    def test_reasons_quote_only_real_records(self):
        """발언 속 사실 진술(투표·기권·득표·경찰 주장·사망·무발언)이 Observation 기록과 일치한다."""
        res = small_build()
        vote_re = re.compile(r"(P\d)님은 (\d)일차 (투표|재투표)에서 (?:(P\d)님에게|(저)에게) 표를 줬습니다")
        abst_re = re.compile(r"(P\d)님은 (\d)일차 (투표|재투표)에서 기권했습니다")
        got_re = re.compile(r"(P\d)님은 (\d)일차 (투표|재투표)에서 (\d)표를 받았습니다")
        claim_re = re.compile(r"(P\d)님이 경찰이라며 (P\d)님을 마피아로 지목했습니다")
        died_re = re.compile(r"(P\d)님이 (P\d)님을 의심하다가 (\d)일차 밤에 사망했습니다")
        quiet_re = re.compile(r"(P\d)님은 오늘 아직 한 번도 발언하지 않았습니다")
        night_re = re.compile(r"어젯밤 (P\d)님이 (사망|죽|희생)")
        checked = 0
        for e in all_examples(res):
            msg = json.loads(e.output).get("message") or ""
            f = extract(e.observation)
            ballots = {(b.day, b.round, b.voter): b.target for b in f.ballots}
            for m in vote_re.finditer(msg):
                voter, day, rnd = m.group(1), int(m.group(2)), 1 if m.group(3) == "투표" else 2
                target = f.me if m.group(5) else m.group(4)
                self.assertEqual(ballots.get((day, rnd, voter)), target, msg)
                checked += 1
            for m in abst_re.finditer(msg):
                key = (int(m.group(2)), 1 if m.group(3) == "투표" else 2, m.group(1))
                self.assertIn(key, ballots)
                self.assertIsNone(ballots[key], msg)
                checked += 1
            for m in got_re.finditer(msg):
                day, rnd = int(m.group(2)), 1 if m.group(3) == "투표" else 2
                n = sum(1 for (d, r, _), t in ballots.items() if d == day and r == rnd and t == m.group(1))
                self.assertEqual(n, int(m.group(4)), msg)
                checked += 1
            for m in claim_re.finditer(msg):
                self.assertTrue(any(c.claimer == m.group(1) and c.target == m.group(2) and c.is_mafia for c in f.claims), msg)
                checked += 1
            for m in died_re.finditer(msg):
                self.assertEqual(f.killed_at_night.get(m.group(1)), int(m.group(3)), msg)
                checked += 1
            for m in quiet_re.finditer(msg):
                self.assertFalse(f.speeches_today(m.group(1)), msg)
                checked += 1
            for m in night_re.finditer(msg):
                self.assertIn(m.group(1), f.night_results.get(f.day - 1, []), msg)
                checked += 1
        self.assertGreater(checked, 20)

    def test_citizen_votes_not_suspiciously_accurate(self):
        """시민이 숨은 정보를 봤다면 마피아 적중률이 비정상적으로 높을 것이다."""
        res = small_build()
        rate = res.citizen_votes_on_mafia / res.citizen_votes
        self.assertLess(rate, 0.7)

    def test_write_outputs_and_determinism(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                write(build(per_style=40, val_ratio=0.1, seed=7), d, per_style=40, val_ratio=0.1, seed=7)
            for st in STYLES:
                for split in ("train", "val"):
                    a = (Path(d1) / st / f"{split}.jsonl").read_text(encoding="utf-8")
                    b = (Path(d2) / st / f"{split}.jsonl").read_text(encoding="utf-8")
                    self.assertEqual(a, b)
            manifest = json.loads((Path(d1) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(manifest["styles"]), sorted(STYLES))
            self.assertEqual(manifest["styles"]["logical"]["train"]["examples"], 36)
            self.assertTrue((Path(d1) / "preview.txt").read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    unittest.main()
