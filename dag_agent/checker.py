"""The only judge of pass/fail. Never trusts the worker.

- Every declared file must exist (and be non-empty, except __init__.py).
- Every class styled in the task's CSS must be used by its HTML (css_check.py).
- kind "tests": the command runs in the Docker sandbox; pass only on exit code 0.
  pytest exit code 5 ("no tests collected") is a failure.
- kind "review": a separate reviewer call (medium model) returns a JSON verdict.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from dag_agent.config import Settings
from dag_agent.css_check import unused_css_classes
from dag_agent.models import CheckResult, ModelTier, Task, TokenUsage
from dag_agent.planner import extract_json
from dag_agent.sandbox import run_in_sandbox
from dag_agent.tools import ToolError, resolve_in_workspace

PYTEST_NO_TESTS = 5
MAX_REVIEW_FILE_CHARS = 15000

REVIEWER_SYSTEM_PROMPT = """\
You are a strict reviewer. You check whether files meet acceptance criteria.
Judge only what is in the files. Do not assume anything not shown.
Reply with ONLY a JSON object: {"passed": true|false, "reasons": ["..."]}
"""


class Verdict(BaseModel):
    passed: bool
    reasons: list[str] = []


class Checker:
    def __init__(self, llm, settings: Settings, workspace: Path, run_id: str):
        self.llm = llm
        self.settings = settings
        self.workspace = workspace
        self.run_id = run_id
        self.check_count = 0

    async def check(self, task: Task) -> CheckResult:
        problems = missing_files(self.workspace, task)
        if len(problems) > 0:
            return CheckResult(passed=False, output="Declared files missing or empty:\n- " + "\n- ".join(problems))
        unused = unused_css_classes(self.workspace, task.files)
        if len(unused) > 0:
            return CheckResult(passed=False, output=unused_css_message(unused))
        if task.acceptance_check.kind == "tests":
            return await self.run_tests(task)
        return await self.review(task)

    async def run_tests(self, task: Task) -> CheckResult:
        self.check_count += 1
        container = f"dag-{self.run_id}-check-{task.id}-{self.check_count}".replace("_", "-")
        command = task.acceptance_check.command or ""
        result = await run_in_sandbox(self.workspace, command, self.settings.test_timeout_seconds, container)
        output = f"$ {command}\nexit code {result.exit_code}\n{result.output}"
        if result.exit_code == PYTEST_NO_TESTS:
            return CheckResult(passed=False, output=output + "\nNo tests were collected: the task must include real tests.")
        return CheckResult(passed=result.exit_code == 0, output=output)

    async def review(self, task: Task) -> CheckResult:
        model = self.settings.model_names()[ModelTier.MEDIUM]
        prompt = build_review_prompt(self.workspace, task)
        try:
            response = await self.llm.complete(model, REVIEWER_SYSTEM_PROMPT, [{"role": "user", "content": prompt}], [])
        except Exception as error:
            return CheckResult(passed=False, output=f"reviewer call failed: {type(error).__name__}: {error}", model=model)
        verdict = parse_verdict(response.text)
        if verdict is None:
            return CheckResult(
                passed=False, output=f"unparseable reviewer verdict: {response.text[:500]}", usage=response.usage, model=response.model or model
            )
        output = "Reviewer: " + ("PASSED" if verdict.passed else "FAILED") + "\n- " + "\n- ".join(verdict.reasons)
        return CheckResult(passed=verdict.passed, output=output, usage=response.usage, model=response.model or model)


def unused_css_message(unused: list[str]) -> str:
    names = ", ".join("." + name for name in unused)
    return (
        f"CSS and HTML do not match. These CSS classes are not used by any HTML element: {names}\n"
        'Note: ".nav" matches class="nav", not the <nav> tag. For each one, add the class to the right '
        "HTML element, or change the selector to one that exists, or delete the rule."
    )


def missing_files(workspace: Path, task: Task) -> list[str]:
    problems = []
    for path in task.files:
        try:
            full = resolve_in_workspace(workspace, path)
        except ToolError as error:
            problems.append(str(error))
            continue
        if not full.is_file():
            problems.append(f"{path} does not exist")
        elif full.stat().st_size == 0 and full.name != "__init__.py":
            problems.append(f"{path} is empty")
    return problems


def build_review_prompt(workspace: Path, task: Task) -> str:
    parts = [
        f"Task: {task.title}",
        f"Description: {task.description}",
        f"Acceptance criteria: {task.acceptance_check.criteria}",
        "",
        "Files:",
    ]
    for path in task.files:
        text = resolve_in_workspace(workspace, path).read_text(encoding="utf-8", errors="replace")
        parts.append(f"===== {path} =====")
        parts.append(text[:MAX_REVIEW_FILE_CHARS])
    return "\n".join(parts)


def parse_verdict(text: str) -> Verdict | None:
    try:
        return Verdict.model_validate_json(extract_json(text))
    except (ValidationError, ValueError, json.JSONDecodeError):
        return None
