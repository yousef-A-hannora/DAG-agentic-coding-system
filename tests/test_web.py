"""Web interface tests: a real server on a free port, runs made with the fake LLM."""

import asyncio
import json
import threading
import urllib.error
import urllib.request

import pytest

from dag_agent.web import RunManager, make_server
from tests.fake_run import build_fake_run

RUN_ID = "run_20260101_120000"


@pytest.fixture
def server(tmp_path):
    asyncio.run(build_fake_run(tmp_path, RUN_ID))
    manager = RunManager(tmp_path)
    http_server = make_server(manager, port=0)
    port = http_server.server_address[1]
    http_server.RequestHandlerClass.allowed_hosts = {f"127.0.0.1:{port}"}
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", tmp_path
    http_server.shutdown()
    http_server.server_close()


def get(url: str, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def post(url: str, body: bytes, content_type: str = "application/json"):
    request = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_index_and_assets_are_served(server):
    base, _root = server
    status, html = get(base + "/")
    assert status == 200
    assert "DAG Coding Agent" in html
    assert get(base + "/app.js")[0] == 200
    assert get(base + "/style.css")[0] == 200


def test_status_reports_missing_key(server):
    base, _root = server
    status, body = get(base + "/api/status")
    data = json.loads(body)
    assert status == 200
    assert data["has_api_key"] is False
    assert "api_key" not in json.dumps(data["settings"])


def test_runs_are_listed_with_their_result(server):
    base, _root = server
    runs = json.loads(get(base + "/api/runs")[1])["runs"]
    assert len(runs) == 1
    assert runs[0]["run_id"] == RUN_ID
    assert runs[0]["status"] == "success"
    assert runs[0]["request"].startswith("Make a website")


def test_event_stream_replays_trace_and_ends(server):
    base, _root = server
    status, body = get(base + f"/api/runs/{RUN_ID}/events")
    assert status == 200
    events = []
    for line in body.splitlines():
        if line.startswith("data: {") and '"event"' in line:
            events.append(json.loads(line[len("data: "):])["event"])
    assert events[0] == "run_start"
    assert events[-1] == "run_end"
    assert "attempt" in events and "plan" in events
    assert body.rstrip().endswith("event: done\ndata: {}")


def test_generated_files_can_be_listed_and_read(server):
    base, _root = server
    files = json.loads(get(base + f"/api/runs/{RUN_ID}/files")[1])["files"]
    assert "static/style.css" in files
    content = json.loads(get(base + f"/api/runs/{RUN_ID}/file?path=static/style.css")[1])["content"]
    assert content == "ok from styles\n"


def test_file_endpoint_blocks_path_traversal(server):
    base, root = server
    (root / "secret.txt").write_text("top secret")
    status, body = get(base + f"/api/runs/{RUN_ID}/file?path=../../secret.txt")
    assert status == 400
    assert "top secret" not in body


def test_bad_and_unknown_run_ids(server):
    base, _root = server
    assert get(base + "/api/runs/..%2F..%2Fetc")[0] in (400, 404)
    assert get(base + "/api/runs/run_missing")[0] == 404


def test_other_host_headers_are_rejected(server):
    base, _root = server
    status, _body = get(base + "/api/status", headers={"Host": "evil.example.com"})
    assert status == 403


def test_start_requires_json(server):
    base, _root = server
    status, _body = post(base + "/api/runs", b"request=hi", content_type="application/x-www-form-urlencoded")
    assert status == 415


def test_start_without_api_key_explains_why(server):
    base, _root = server
    status, body = post(base + "/api/runs", json.dumps({"request": "build a thing"}).encode())
    assert status == 409
    assert "No API key" in body["error"]


def test_start_rejects_empty_request(server):
    base, _root = server
    status, body = post(base + "/api/runs", json.dumps({"request": "  "}).encode())
    assert status == 400
