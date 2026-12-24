"""Safety tests: path jail, write allowlist, tool allowlist, command allowlist,
Docker flags, secret redaction, settings loading."""

import asyncio
import json

import pytest

from dag_agent.config import load_settings
from dag_agent.sandbox import CommandNotAllowed, build_docker_argv, parse_allowed_command
from dag_agent.tools import ToolError, Toolbox
from dag_agent.trace import Trace
from tests.helpers import make_task


def make_toolbox(tmp_path, tools=None, files=None):
    task = make_task("t", files=files or ["src/app.py", "tests/test_app.py"])
    task.subagent.tools = tools or ["read_file", "write_file", "list_files", "run_tests"]
    return Toolbox(tmp_path, task, test_timeout_seconds=5, container_prefix="test")


def call(toolbox, name, **arguments):
    return asyncio.run(toolbox.call(name, arguments))


# ---------------------------------------------------------------- path jail


@pytest.mark.parametrize("bad_path", ["../outside.txt", "src/../../outside.txt", "/etc/passwd", "C:/Windows/win.ini", "..\\x.py"])
def test_read_file_blocks_path_traversal(tmp_path, bad_path):
    toolbox = make_toolbox(tmp_path)
    with pytest.raises(ToolError, match="rejected"):
        call(toolbox, "read_file", path=bad_path)


def test_write_file_blocks_path_traversal(tmp_path):
    toolbox = make_toolbox(tmp_path)
    with pytest.raises(ToolError, match="rejected"):
        call(toolbox, "write_file", path="../evil.py", content="x")
    assert not (tmp_path.parent / "evil.py").exists()


def test_write_file_only_writes_declared_files(tmp_path):
    toolbox = make_toolbox(tmp_path)
    with pytest.raises(ToolError, match="may only write"):
        call(toolbox, "write_file", path="other.py", content="x")
    assert not (tmp_path / "other.py").exists()


def test_write_file_accepts_declared_file_and_normalizes_path(tmp_path):
    toolbox = make_toolbox(tmp_path)
    result = call(toolbox, "write_file", path="./src\\app.py", content="print('hi')")
    assert result == "wrote src/app.py (11 chars)"
    assert (tmp_path / "src" / "app.py").read_text() == "print('hi')"
    assert toolbox.files_written == ["src/app.py"]


def test_read_and_list_files_inside_workspace(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("hello")
    (tmp_path / ".hidden").write_text("secret")
    toolbox = make_toolbox(tmp_path)
    assert call(toolbox, "read_file", path="docs/a.md") == "hello"
    assert call(toolbox, "list_files") == "docs/a.md"


def test_tools_outside_the_spec_are_refused(tmp_path):
    toolbox = make_toolbox(tmp_path, tools=["read_file"], files=[])
    names = []
    for schema in toolbox.schemas():
        names.append(schema["name"])
    assert names == ["read_file"]
    with pytest.raises(ToolError, match="not available"):
        call(toolbox, "write_file", path="src/app.py", content="x")


def test_run_tests_refuses_non_allowlisted_command(tmp_path):
    toolbox = make_toolbox(tmp_path)
    with pytest.raises(ToolError, match="not allowlisted"):
        call(toolbox, "run_tests", command="rm -rf /")


# ---------------------------------------------------------------- command allowlist and docker flags


@pytest.mark.parametrize("command", [
    "pytest",
    "pytest -q tests/test_app.py",
    "python -m pytest -x --tb=short tests",
])
def test_allowed_commands(command):
    parse_allowed_command(command)


@pytest.mark.parametrize("command", [
    "bash -c 'pytest'",
    "pytest; rm -rf /",
    "pytest --rootdir=/",
    "pytest ../other",
    "python -c 'import os'",
    "pip install requests",
])
def test_rejected_commands(command):
    with pytest.raises(CommandNotAllowed):
        parse_allowed_command(command)


def test_docker_run_is_isolated_and_gets_no_environment(tmp_path):
    argv, _paths = parse_allowed_command("pytest -q tests")
    docker = build_docker_argv(tmp_path, argv, "c1")
    assert docker[:3] == ["docker", "run", "--rm"]
    assert docker[docker.index("--network") + 1] == "none"
    assert "--memory" in docker and "--pids-limit" in docker
    assert "-e" not in docker and "--env" not in docker and "--env-file" not in docker
    assert docker[-6:] == ["-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"]


# ---------------------------------------------------------------- secrets


def test_trace_redacts_secrets(tmp_path):
    secret = "sk-ant-THIS-IS-SECRET"
    trace = Trace(tmp_path / "trace.jsonl", "r", secrets=[secret])
    trace.write("attempt", error=f"auth failed for key {secret}", nested={"list": [secret]})
    text = (tmp_path / "trace.jsonl").read_text()
    assert secret not in text
    record = json.loads(text)
    assert record["error"] == "auth failed for key [REDACTED]"
    assert record["nested"]["list"] == ["[REDACTED]"]


def test_settings_load_from_env_file_with_inline_comments(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=anthropic   # comment\nLLM_API_KEY=abc\nMODEL_FAST=m1\nMAX_WORKERS=5\n")
    settings = load_settings(env)
    assert settings.provider == "anthropic"
    assert settings.api_key.get_secret_value() == "abc"
    assert settings.model_fast == "m1"
    assert settings.max_workers == 5
    assert "abc" not in repr(settings)
