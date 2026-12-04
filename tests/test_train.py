"""학습 스크립트의 GPU 없이 확인 가능한 부분: 설정 로딩, 답변 마스킹 인코딩, 학습률 스케줄."""

import unittest
from pathlib import Path

from llm_arena.train import TrainConfig, encode_example, lr_lambda

ROOT = Path(__file__).resolve().parent.parent


class FakeTokenizer:
    """문자 하나 = 토큰 하나. Gemma 스타일의 턴 표시를 흉내 낸다."""

    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        assert kw.get("enable_thinking") is False
        text = "B"
        for m in messages:
            text += f"<{m['role']}>{m['content']}E"
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class EncodeTest(unittest.TestCase):
    def test_loss_only_on_answer_and_end_marker(self):
        msgs = [{"role": "system", "content": "rules"}, {"role": "user", "content": "state"},
                {"role": "assistant", "content": '{"action":"PASS"}'}]
        ids, plen = encode_example(FakeTokenizer(), msgs)
        text = "".join(map(chr, ids))
        self.assertEqual(text, 'B<system>rulesE<user>stateE<assistant>{"action":"PASS"}E')
        self.assertEqual(text[:plen], "B<system>rulesE<user>stateE<assistant>")
        self.assertEqual(text[plen:], '{"action":"PASS"}E')  # 답변 + 턴 종료 표시만 학습

    def test_fallback_when_template_prefix_differs(self):
        class Odd(FakeTokenizer):
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
                base = super().apply_chat_template(messages, tokenize, add_generation_prompt, **kw)
                return base if add_generation_prompt else base.replace("B", "X", 1)

        msgs = [{"role": "user", "content": "s"}, {"role": "assistant", "content": "A"}]
        ids, plen = encode_example(Odd(), msgs)
        self.assertEqual("".join(map(chr, ids[plen:])), "A<eos>")


class ScheduleTest(unittest.TestCase):
    def test_warmup_then_cosine(self):
        self.assertAlmostEqual(lr_lambda(0, 100, 5), 0.2)
        self.assertAlmostEqual(lr_lambda(4, 100, 5), 1.0)
        self.assertAlmostEqual(lr_lambda(5, 100, 5), 1.0)
        self.assertLess(lr_lambda(60, 100, 5), 0.5)
        self.assertAlmostEqual(lr_lambda(100, 100, 5), 0.0)


class ConfigTest(unittest.TestCase):
    def test_train_config_matches_trained_inference_config(self):
        import json

        cfg = TrainConfig.from_json(ROOT / "configs" / "train.json")
        self.assertEqual([r.name for r in cfg.runs], ["logical", "aggressive", "cautious", "social"])
        infer = json.loads((ROOT / "configs" / "llm.trained.json").read_text(encoding="utf-8"))
        self.assertEqual([r.out for r in cfg.runs], [infer["adapters"][s] for s in "ABCD"])
        self.assertIsNone(infer["adapters"]["E"])  # 미학습 대조군
        self.assertEqual(cfg.model_id, infer["model_id"])
        for r in cfg.runs:
            self.assertEqual(r.data, f"data/synth/{r.name}")
            self.assertIsNone(r.init)

    def test_v2_config_continues_from_v1(self):
        import json

        v1 = TrainConfig.from_json(ROOT / "configs" / "train.json")
        v2 = TrainConfig.from_json(ROOT / "configs" / "train_v2.json")
        infer = json.loads((ROOT / "configs" / "llm.trained_v2.json").read_text(encoding="utf-8"))
        self.assertEqual([r.init for r in v2.runs], [r.out for r in v1.runs])  # v1 Adapter에서 이어서
        self.assertEqual([r.out for r in v2.runs], [infer["adapters"][s] for s in "ABCD"])
        self.assertTrue(all(r.out != r.init for r in v2.runs))  # v1은 덮어쓰지 않는다
        self.assertIsNone(infer["adapters"]["E"])
        self.assertEqual(v2.lora, v1.lora)


if __name__ == "__main__":
    unittest.main()
