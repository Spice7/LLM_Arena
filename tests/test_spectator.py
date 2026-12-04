"""관전 서버 테스트: 로그 목록, SSE 스트림(완료·진행 중·재접속), 경로 보호."""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tests.helpers import FIXED_ROLES, make_agents

from llm_arena.agents import RandomMockAgent
from llm_arena.engine import JsonlEventWriter, MatchRunner, run_match
from llm_arena.rules import PLAYER_IDS
from llm_arena.spectator.server import SpectatorServer


def read_sse(url, headers=None, timeout=10):
    """SSE를 'end' 이벤트까지 읽어 game 이벤트 목록을 돌려준다."""
    req = urllib.request.Request(url, headers=headers or {})
    events, current = [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\n")
            if line == "":
                if current.get("event") == "end":
                    return events
                if current.get("event") == "game":
                    events.append(json.loads(current["data"]))
                current = {}
            elif not line.startswith(":") and ":" in line:
                key, _, value = line.partition(":")
                current[key] = value.lstrip(" ")
    return events


class SpectatorServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.server = SpectatorServer(self.dir, port=0, poll_interval=0.02, keepalive=0.5)
        self.server.start_background()
        self.base = self.server.url.rstrip("/")

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def get_json(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def test_index_and_static(self):
        for path, ctype in (("/", "text/html"), ("/static/app.js", "javascript"), ("/static/style.css", "text/css")):
            with urllib.request.urlopen(self.base + path, timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertIn(ctype, r.headers["Content-Type"])

    def test_unknown_and_traversal_paths_rejected(self):
        for path in ("/static/../server.py", "/api/stream?file=../../etc/passwd", "/api/stream?file=nope.jsonl", "/nope"):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(self.base + path, timeout=5)
            self.assertEqual(cm.exception.code, 404, path)

    def test_match_list_and_finished_stream(self):
        result = run_match("m-done", make_agents(), seed=1, roles=FIXED_ROLES, log_path=self.dir / "m-done.jsonl")
        listing = self.get_json("/api/matches")["matches"]
        self.assertEqual(listing[0]["match_id"], "m-done")
        self.assertEqual(listing[0]["status"], "COMPLETED")
        self.assertEqual(listing[0]["winner"], "DRAW")
        events = read_sse(self.base + "/api/stream?file=m-done.jsonl")
        self.assertEqual([e["seq"] for e in events], [e.seq for e in result.events])

    def test_resume_with_last_event_id(self):
        run_match("m", make_agents(), seed=1, roles=FIXED_ROLES, log_path=self.dir / "m.jsonl")
        events = read_sse(self.base + "/api/stream?file=m.jsonl", headers={"Last-Event-ID": "10"})
        self.assertEqual(events[0]["seq"], 11)

    def test_live_stream_follows_growing_log(self):
        path = self.dir / "live.jsonl"
        agents = {p: RandomMockAgent(p, seed=i, delay=0.002) for i, p in enumerate(PLAYER_IDS)}
        writer = JsonlEventWriter(path)
        runner = MatchRunner("live", agents, seed=4, event_sink=writer)
        # 첫 이벤트가 쓰이기 전에 스트림을 열 수 있도록 경기를 조금 늦게 시작한다
        done = {}

        def play():
            time.sleep(0.1)
            done["result"] = runner.run()
            writer.close()

        path.touch()
        t = threading.Thread(target=play)
        t.start()
        time.sleep(0.15)  # MATCH_SETUP이 쓰인 뒤
        listing = self.get_json("/api/matches")["matches"]
        live = [m for m in listing if m["match_id"] == "live"]
        events = read_sse(self.base + "/api/stream?file=live.jsonl", timeout=30)
        t.join()
        self.assertEqual([e["seq"] for e in events], [e.seq for e in done["result"].events])
        self.assertTrue(live and live[0]["status"] in ("LIVE", "COMPLETED"))

    def test_summaries_endpoint(self):
        from llm_arena.rotation import ADAPTER_SLOTS, run_rotation_set

        slots = {s: RandomMockAgent(s, seed=i) for i, s in enumerate(ADAPTER_SLOTS)}
        run_rotation_set("s1", slots, seed=1, log_dir=self.dir / "s1")
        data = self.get_json("/api/summaries")["summaries"]
        self.assertEqual(data[0]["file"], "s1/summary.json")
        self.assertEqual(sorted(data[0]["summary"]["adapters"]), list(ADAPTER_SLOTS))
        self.assertNotIn("rows", data[0]["summary"])
        files = {m["file"] for m in self.get_json("/api/matches")["matches"]}
        self.assertEqual(files, {f"s1/s1-m{i}.jsonl" for i in range(1, 6)})


if __name__ == "__main__":
    unittest.main()
