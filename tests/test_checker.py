"""Checker tests. The Docker tests run only when the sandbox image is available."""

import asyncio
import os
import subprocess

import pytest

from dag_agent.checker import Checker
from dag_agent.models import AcceptanceCheck, LLMResponse, TokenUsage
from dag_agent.sandbox import RUNNER_IMAGE, docker_available
from tests.helpers import fake_settings, make_final_task, make_task


class VerdictLLM:
    def __init__(self, text):
        self.text = text
        self.models = []

    async def complete(self, model, system, messages, tools):
        self.models.append(model)
        return LLMResponse(text=self.text, usage=TokenUsage(input_tokens=7, output_tokens=3))


def check(checker, task):
    return asyncio.run(checker.check(task))


def test_missing_declared_file_fails_without_calling_anything(tmp_path):
    llm = VerdictLLM('{"passed": true}')
    checker = Checker(llm, fake_settings(), tmp_path, "r")
    result = check(checker, make_task("a"))
    assert not result.passed
    assert "a.txt does not exist" in result.output
    assert llm.models == []


def test_review_uses_medium_model_and_its_verdict(tmp_path):
    (tmp_path / "a.txt").write_text("content")
    llm = VerdictLLM('```json\n{"passed": false, "reasons": ["too short"]}\n```')
    checker = Checker(llm, fake_settings(), tmp_path, "r")
    result = check(checker, make_task("a"))
    assert not result.passed
    assert "too short" in result.output
    assert llm.models == ["fake-medium"]
    assert result.model == "fake-medium"


def test_unparseable_review_verdict_fails(tmp_path):
    (tmp_path / "a.txt").write_text("content")
    checker = Checker(VerdictLLM("looks great to me!"), fake_settings(), tmp_path, "r")
    assert not check(checker, make_task("a")).passed


# ---------------------------------------------------------------- real sandbox


def image_ready() -> bool:
    if not docker_available():
        return False
    found = subprocess.run(["docker", "image", "inspect", RUNNER_IMAGE], capture_output=True)
    return found.returncode == 0


needs_docker = pytest.mark.skipif(not image_ready(), reason="Docker sandbox image not built")


def write_e2e_task(test_body: str, tmp_path):
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_e2e.py").write_text(test_body)
    return make_final_task(["x"])


@needs_docker
def test_sandbox_passing_tests_pass(tmp_path):
    task = write_e2e_task("def test_ok():\n    assert 1 + 1 == 2\n", tmp_path)
    result = check(Checker(None, fake_settings(), tmp_path, "t1"), task)
    assert result.passed, result.output


@needs_docker
def test_sandbox_failing_tests_fail(tmp_path):
    task = write_e2e_task("def test_bad():\n    assert False, 'boom'\n", tmp_path)
    result = check(Checker(None, fake_settings(), tmp_path, "t2"), task)
    assert not result.passed
    assert "boom" in result.output


@needs_docker
def test_sandbox_no_tests_collected_fails(tmp_path):
    task = write_e2e_task("# no tests here\n", tmp_path)
    result = check(Checker(None, fake_settings(), tmp_path, "t3"), task)
    assert not result.passed
    assert "No tests were collected" in result.output


@needs_docker
def test_sandbox_has_no_network_and_no_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "host-secret")
    body = (
        "import os, socket\n"
        "def test_no_key():\n"
        "    assert 'LLM_API_KEY' not in os.environ\n"
        "    assert 'host-secret' not in str(os.environ)\n"
        "def test_no_network():\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
        "        reached = True\n"
        "    except OSError:\n"
        "        reached = False\n"
        "    assert not reached\n"
    )
    task = write_e2e_task(body, tmp_path)
    result = check(Checker(None, fake_settings(), tmp_path, "t4"), task)
    assert result.passed, result.output
    assert os.environ["LLM_API_KEY"] == "host-secret"


@needs_docker
def test_sandbox_timeout_fails(tmp_path):
    task = write_e2e_task("import time\ndef test_slow():\n    time.sleep(30)\n", tmp_path)
    settings = fake_settings()
    settings.test_timeout_seconds = 5
    result = check(Checker(None, settings, tmp_path, "t5"), task)
    assert not result.passed
    assert "Timed out" in result.output
