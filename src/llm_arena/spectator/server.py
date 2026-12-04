"""실시간 관전 서버 (표준 라이브러리만 사용).

엔진은 이벤트마다 JSONL 로그에 한 줄씩 기록하고, 이 서버는 그 파일을 따라 읽어
브라우저에 Server-Sent Events로 전달한다. 엔진은 서버를 모르므로, 서버나 브라우저에
문제가 생겨도 경기는 영향을 받지 않는다. 끝난 로그를 열면 같은 화면이 리플레이가 된다.

- GET /                     관전 화면
- GET /static/<file>        정적 파일
- GET /api/matches          로그 목록(진행 중/종료/중단)
- GET /api/stream?file=...  SSE 스트림 (Last-Event-ID 재접속 지원)
- GET /api/summaries        5경기 세트 summary.json 목록과 내용

관전자 화면은 서버 전체 로그(역할·밤 행동·원본 출력 포함)를 받는다. Agent 입력과는 무관하다.
기본적으로 127.0.0.1에만 바인딩한다.
"""

from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {"index.html", "app.js", "style.css"}


def _read_last_line(path: Path, chunk: int = 65536) -> str | None:
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - chunk))
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    lines = [ln for ln in lines if ln.strip()]
    return lines[-1] if lines else None


def describe_log(path: Path, root: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as f:
            first = f.readline()
        setup = json.loads(first)
        if setup.get("type") != "MATCH_SETUP":
            return None
        last_line = _read_last_line(path)
        last = json.loads(last_line) if last_line else setup
    except (OSError, ValueError):
        return None
    data = setup["data"]
    meta = data.get("metadata") or {}
    finished = last.get("type") == "MATCH_END"
    status = "LIVE"
    winner = None
    if finished:
        status = last["data"].get("status", "COMPLETED")
        winner = last["data"].get("winner")
    stat = path.stat()
    return {
        "file": path.relative_to(root).as_posix(),
        "match_id": data.get("match_id"),
        "set_id": meta.get("set_id"),
        "status": status,
        "winner": winner,
        "day": last.get("day"),
        "mtime": stat.st_mtime,
        "updated_seconds_ago": round(time.time() - stat.st_mtime, 1),
    }


class SpectatorHandler(BaseHTTPRequestHandler):
    server: "SpectatorServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if self.server.verbose:
            super().log_message(format, *args)

    # --------------------------------------------------------------- utils
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _resolve_log(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        root = self.server.log_dir
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or path.suffix != ".jsonl" or not path.is_file():
            return None
        return path

    # ------------------------------------------------------------- routing
    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path in ("/", "/index.html"):
                return self._static("index.html")
            if url.path.startswith("/static/"):
                return self._static(url.path[len("/static/"):])
            if url.path == "/api/matches":
                return self._matches()
            if url.path == "/api/stream":
                return self._stream(query.get("file", [None])[0])
            if url.path == "/api/summaries":
                return self._summaries()
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        except (BrokenPipeError, ConnectionResetError):
            return None

    def _static(self, name: str) -> None:
        if name not in STATIC_FILES:
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        body = (STATIC_DIR / name).read_bytes()
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or name.endswith(".js"):
            ctype += "; charset=utf-8"
        self._send(200, body, ctype)

    def _matches(self) -> None:
        root = self.server.log_dir
        items = [d for p in root.rglob("*.jsonl") if (d := describe_log(p, root))]
        items.sort(key=lambda d: d["mtime"], reverse=True)
        self._json({"log_dir": str(root), "matches": items})

    def _summaries(self) -> None:
        root = self.server.log_dir
        out = []
        for p in sorted(root.rglob("summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            data.pop("rows", None)
            out.append({"file": p.relative_to(root).as_posix(), "summary": data})
        self._json({"summaries": out})

    def _stream(self, rel: str | None) -> None:
        path = self._resolve_log(rel)
        if path is None:
            return self._error(HTTPStatus.NOT_FOUND, "log not found")
        try:
            last_id = int(self.headers.get("Last-Event-ID") or -1)
        except ValueError:
            last_id = -1

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.write(b"retry: 2000\n\n")
        self.wfile.flush()

        idle = 0.0
        with path.open("r", encoding="utf-8") as f:
            while not self.server.stopping.is_set():
                pos = f.tell()
                line = f.readline()
                if line and not line.endswith("\n"):
                    f.seek(pos)  # 아직 다 쓰이지 않은 줄
                    line = ""
                if not line:
                    time.sleep(self.server.poll_interval)
                    idle += self.server.poll_interval
                    if idle >= self.server.keepalive:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        idle = 0.0
                    continue
                idle = 0.0
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                if event["seq"] <= last_id:
                    continue
                self.wfile.write(f"id: {event['seq']}\nevent: game\ndata: {line}\n\n".encode("utf-8"))
                self.wfile.flush()
                if event["type"] == "MATCH_END" and event["visibility"]["scope"] == "SERVER":
                    self.wfile.write(b"event: end\ndata: {}\n\n")
                    self.wfile.flush()
                    return


class SpectatorServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        log_dir: str | Path,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        poll_interval: float = 0.25,
        keepalive: float = 15.0,
        verbose: bool = False,
    ):
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval = poll_interval
        self.keepalive = keepalive
        self.verbose = verbose
        self.stopping = threading.Event()
        super().__init__((host, port), SpectatorHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"

    def start_background(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self.stopping.set()
        self.shutdown()
        self.server_close()


def serve(log_dir: str | Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = SpectatorServer(log_dir, host, port)
    print(f"관전 서버: {server.url}  (로그 폴더: {server.log_dir})  — 종료: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
