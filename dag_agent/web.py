"""A small local web interface. Standard library only, no framework.

  GET  /                          the single-page UI (dag_agent/ui/)
  GET  /api/status                API key present? Docker? models
  GET  /api/runs                  past and active runs
  POST /api/runs                  start a run {request, plan_only, max_workers}
  GET  /api/runs/<id>             one run: summary of start/end + console log
  GET  /api/runs/<id>/events      Server-Sent Events: the run's trace.jsonl, live
  GET  /api/runs/<id>/files       files the run generated
  GET  /api/runs/<id>/file?path=  one generated file (jailed to the workspace)

The server binds to 127.0.0.1 only and rejects other Host headers.
Every run writes trace.jsonl; the UI simply follows that file.
"""

import asyncio
import json
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dag_agent.app import new_run_id, public_settings, run_agent
from dag_agent.config import load_settings
from dag_agent.sandbox import docker_available
from dag_agent.tools import ToolError, is_hidden_or_generated, resolve_in_workspace

UI_FOLDER = Path(__file__).resolve().parent / "ui"
UI_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")
POLL_SECONDS = 0.4
HEARTBEAT_SECONDS = 15
MAX_FILE_CHARS = 200_000
MAX_REQUEST_BYTES = 20_000


class RunManager:
    """Starts runs in background threads and answers questions about runs."""

    def __init__(self, project_root: Path, runs_dir: Path | None = None):
        self.project_root = project_root
        self.runs_dir = runs_dir or project_root / "runs"
        self.lock = threading.Lock()
        self.active: dict[str, threading.Thread] = {}
        self.logs: dict[str, list[str]] = {}

    def settings(self):
        return load_settings(self.project_root / ".env")  # re-read, so a new key works without restart

    def workspace_for(self, run_id: str) -> Path:
        return (self.project_root / self.settings().workspace_root / run_id).resolve()

    def trace_for(self, run_id: str) -> Path:
        return self.runs_dir / run_id / "trace.jsonl"

    # ------------------------------------------------------------ starting runs

    def start(self, request: str, plan_only: bool, max_workers: int | None) -> str:
        settings = self.settings()
        if not settings.has_api_key():
            raise ValueError("No API key: set LLM_API_KEY in .env (copy .env.example), then try again.")
        if max_workers is not None:
            settings.max_workers = max_workers
        with self.lock:
            if self.running_ids():
                raise ValueError("A run is already in progress. Wait for it to finish.")
            run_id = new_run_id()
            self.logs[run_id] = []
            thread = threading.Thread(
                target=self.run_in_thread, args=(run_id, request, plan_only, settings), daemon=True
            )
            self.active[run_id] = thread
            thread.start()
        return run_id

    def run_in_thread(self, run_id, request, plan_only, settings) -> None:
        def log(line: str) -> None:
            self.logs[run_id].append(line)

        try:
            asyncio.run(run_agent(request, settings, self.project_root, run_id, plan_only=plan_only, log=log))
        finally:
            with self.lock:
                self.active.pop(run_id, None)

    def running_ids(self) -> list[str]:
        alive = []
        for run_id, thread in self.active.items():
            if thread.is_alive():
                alive.append(run_id)
        return alive

    def is_running(self, run_id: str) -> bool:
        return run_id in self.running_ids()

    # ------------------------------------------------------------ reading runs

    def list_runs(self) -> list[dict]:
        runs = []
        if not self.runs_dir.exists():
            return runs
        for folder in sorted(self.runs_dir.iterdir(), reverse=True):
            if folder.is_dir() and (folder / "trace.jsonl").exists():
                runs.append(self.describe(folder.name))
        return runs

    def describe(self, run_id: str) -> dict:
        start, end = first_and_last_events(self.trace_for(run_id))
        if end is not None:
            status = end.get("status", "finished")
        elif self.is_running(run_id):
            status = "running"
        else:
            status = "interrupted"
        return {
            "run_id": run_id,
            "request": (start or {}).get("request", ""),
            "plan_only": (start or {}).get("plan_only", False),
            "started": (start or {}).get("ts"),
            "ended": (end or {}).get("ts"),
            "status": status,
            "log": self.logs.get(run_id, []),
        }

    def list_files(self, run_id: str) -> list[str]:
        workspace = self.workspace_for(run_id)
        if not workspace.is_dir():
            return []
        files = []
        for path in sorted(workspace.rglob("*")):
            if path.is_file() and not is_hidden_or_generated(path, workspace):
                files.append(path.relative_to(workspace).as_posix())
        return files

    def read_file(self, run_id: str, relative_path: str) -> str:
        full = resolve_in_workspace(self.workspace_for(run_id), relative_path)
        if not full.is_file():
            raise ToolError(f"file not found: {relative_path}")
        return full.read_text(encoding="utf-8", errors="replace")[:MAX_FILE_CHARS]


def first_and_last_events(trace_path: Path) -> tuple[dict | None, dict | None]:
    """The run_start event and the run_end event (None if the run has not ended)."""
    if not trace_path.exists():
        return None, None
    start = None
    end = None
    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = parse_line(line)
            if record is None:
                continue
            if record.get("event") == "run_start" and start is None:
                start = record
            if record.get("event") == "run_end":
                end = record
    return start, end


def parse_line(line: str) -> dict | None:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- HTTP handler


class Handler(BaseHTTPRequestHandler):
    manager: RunManager  # set by make_server
    allowed_hosts: set[str]

    def log_message(self, format, *args):  # keep the console quiet
        pass

    # ------------------------------------------------------------ routing

    def do_GET(self):
        if not self.host_is_allowed():
            return self.send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
        url = urlparse(self.path)
        if url.path in UI_FILES:
            return self.send_ui_file(url.path)
        if url.path == "/api/status":
            return self.send_json(self.status())
        if url.path == "/api/runs":
            return self.send_json({"runs": self.manager.list_runs()})

        parts = url.path.strip("/").split("/")
        if len(parts) >= 3 and parts[0] == "api" and parts[1] == "runs":
            run_id = parts[2]
            if not RUN_ID_PATTERN.match(run_id):
                return self.send_json({"error": "bad run id"}, HTTPStatus.BAD_REQUEST)
            action = parts[3] if len(parts) > 3 else ""
            return self.route_run(run_id, action, parse_qs(url.query))
        return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def route_run(self, run_id: str, action: str, query: dict):
        if not self.manager.trace_for(run_id).exists() and not self.manager.is_running(run_id):
            return self.send_json({"error": "unknown run"}, HTTPStatus.NOT_FOUND)
        if action == "":
            return self.send_json(self.manager.describe(run_id))
        if action == "events":
            return self.stream_events(run_id)
        if action == "files":
            return self.send_json({"files": self.manager.list_files(run_id)})
        if action == "file":
            path = query.get("path", [""])[0]
            try:
                return self.send_json({"path": path, "content": self.manager.read_file(run_id, path)})
            except ToolError as error:
                return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.host_is_allowed():
            return self.send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
        raw_body = self.read_body()  # always read it, so the connection closes cleanly
        if urlparse(self.path).path != "/api/runs":
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        # Requiring JSON means a cross-site form cannot start a run (it would need a CORS preflight).
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.send_json({"error": "expected application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        body = parse_json_object(raw_body)
        if body is None:
            return self.send_json({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)

        request = str(body.get("request", "")).strip()
        if request == "":
            return self.send_json({"error": "request is empty"}, HTTPStatus.BAD_REQUEST)
        max_workers = parse_workers(body.get("max_workers"))
        try:
            run_id = self.manager.start(request, bool(body.get("plan_only")), max_workers)
        except ValueError as error:
            return self.send_json({"error": str(error)}, HTTPStatus.CONFLICT)
        return self.send_json({"run_id": run_id}, HTTPStatus.CREATED)

    # ------------------------------------------------------------ helpers

    def host_is_allowed(self) -> bool:
        """Block DNS-rebinding: only answer requests addressed to localhost."""
        host = self.headers.get("Host", "")
        return host in self.allowed_hosts

    def status(self) -> dict:
        settings = self.manager.settings()
        return {
            "has_api_key": settings.has_api_key(),
            "docker": docker_available(),
            "settings": public_settings(settings),
            "running": self.manager.running_ids(),
        }

    def read_body(self) -> bytes | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > MAX_REQUEST_BYTES:
            return None
        return self.rfile.read(length)

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK):
        data = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_ui_file(self, route: str):
        name, content_type = UI_FILES[route]
        data = (UI_FOLDER / name).read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def stream_events(self, run_id: str):
        """Follow trace.jsonl and push each line as an SSE message until run_end."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        trace_path = self.manager.trace_for(run_id)
        offset = 0
        buffer = ""
        last_write = time.monotonic()
        try:
            while True:
                chunk, offset = read_from(trace_path, offset)
                buffer += chunk
                lines = buffer.split("\n")
                buffer = lines.pop()  # keep a partial last line for the next read
                for line in lines:
                    if line.strip() == "":
                        continue
                    self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                    last_write = time.monotonic()
                    record = parse_line(line)
                    if record is not None and record.get("event") == "run_end":
                        self.wfile.write(b"event: done\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                self.wfile.flush()
                if not self.manager.is_running(run_id) and chunk == "":
                    self.wfile.write(b"event: done\ndata: {}\n\n")  # interrupted run: nothing more will come
                    self.wfile.flush()
                    return
                if time.monotonic() - last_write > HEARTBEAT_SECONDS:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    last_write = time.monotonic()
                time.sleep(POLL_SECONDS)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # the browser went away


def read_from(path: Path, offset: int) -> tuple[str, int]:
    if not path.exists():
        return "", offset
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read()
    return data.decode("utf-8", errors="replace"), offset + len(data)


def parse_json_object(raw: bytes | None) -> dict | None:
    if raw is None:
        return None
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if isinstance(body, dict):
        return body
    return None


def parse_workers(value) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= number <= 8:
        return number
    return None


def make_server(manager: RunManager, port: int) -> ThreadingHTTPServer:
    class BoundHandler(Handler):
        pass

    BoundHandler.manager = manager
    BoundHandler.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    server = ThreadingHTTPServer(("127.0.0.1", port), BoundHandler)
    server.daemon_threads = True
    return server


def serve(project_root: Path, port: int = 8765, runs_dir: Path | None = None) -> None:
    server = make_server(RunManager(project_root, runs_dir), port)
    print(f"DAG agent UI: http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
