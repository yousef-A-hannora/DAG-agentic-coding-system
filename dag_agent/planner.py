"""The planner: turns a request into a validated Plan, and repairs a broken DAG.

The LLM proposes, the code (validation.py) decides. Invalid plans are sent back
with the error list, at most MAX_REPLANS times.
"""

import json

from pydantic import BaseModel, ValidationError

from dag_agent.models import Plan, Task, TokenUsage, add_usage
from dag_agent.scheduler import RepairRequest
from dag_agent.trace import Trace
from dag_agent.validation import validate_plan

MAX_REPLANS = 2

PLANNER_SYSTEM_PROMPT = """\
You are the planner of an autonomous coding agent. You split a coding request into a
DAG of tasks. Each task is done by its own subagent, whose spec you write. Tasks run in
parallel when their deps allow it, so define the interfaces between tasks precisely.

## Environment (fixed, cannot be changed)
- Code runs and is tested in a sandbox: Python 3.12, Flask 3, Werkzeug, Jinja2, sqlite3
  (stdlib), pytest. NO network and NO package installation. Use only these and the stdlib.
- Static front-end files (HTML templates, CSS, vanilla JS) are fine. No npm, no build step.
- All paths are relative to the project root. Tests run from the project root with
  `python -m pytest`, so `import app` works for a top-level app.py.
- Subagent tools: read_file, write_file, list_files, run_tests. Nothing else exists.

## Task rules
- `id`: short snake_case, unique. `deps`: ids this task needs finished first.
- `score`: difficulty 1-10 (1-4 easy, 5-7 medium, 8-10 hard). It picks the model.
- `files`: every file this task may write. A task can only write these files. Avoid two
  tasks writing the same file (they would be serialized). A task that has files must list
  "write_file" in its tools; a task with no files must not.
- `acceptance_check` proves the task is done; it is run by code, not trusted from the worker:
  - A task that writes any .py file MUST use {"kind": "tests", "command": "pytest -q tests/test_<name>.py"}
    and MUST list that test file in its own `files`. The worker writes the tests too.
    Allowed commands: `pytest` or `python -m pytest`, flags only -q -x -v --tb=short, then paths.
    Test paths must be files of this task or of tasks it depends on.
  - Other tasks (templates, CSS, docs) use {"kind": "review", "criteria": "<what a reviewer must confirm>"}.
- Put the CSS file and ALL HTML templates in the same task, so class names match.
- State shared by several tasks must have one exact definition, repeated in every task that uses
  it: session keys (e.g. session["user_id"], also when templates test for login), template
  variable names, function names, route endpoint names, flash categories.
- If pages change with login state, the end-to-end tests must check the menu both logged out
  and logged in (e.g. after login "Logout" is shown and "Sign up" is not).
- Exactly ONE final task, id "integration": it depends directly or indirectly on every other
  task, nothing depends on it. It merges the pieces (e.g. owns the app entry point if no one
  else does) and writes tests/test_e2e.py with end-to-end tests. Its check runs the whole
  suite: {"kind": "tests", "command": "pytest -q"}.
- `subagent.system_prompt`: a focused role prompt for that subagent: what it builds, the exact
  module/function/route/template names it must use or provide, coding conventions, and how to
  test it. Repeat the shared interface contract in every subagent that touches it.
- `subagent.tools`: a subset of [read_file, write_file, list_files, run_tests]. Give run_tests
  to code tasks so they can test before finishing.
- Prefer 4-8 tasks. Keep the dependency chain short to allow parallel work.

## Output
Return ONLY a JSON object, no prose, in this shape:
{
  "summary": "one paragraph: architecture and shared interfaces",
  "tasks": [
    {
      "id": "db_layer",
      "title": "...",
      "description": "... precise spec ...",
      "deps": [],
      "score": 4,
      "files": ["db.py", "tests/test_db.py"],
      "acceptance_check": {"kind": "tests", "command": "pytest -q tests/test_db.py"},
      "subagent": {"name": "db_engineer", "system_prompt": "...", "tools": ["read_file", "write_file", "list_files", "run_tests"]}
    }
  ]
}
"""

REPAIR_INSTRUCTIONS = """\
A task failed three times. Repair the unfinished part of the DAG.

Rules:
- Frozen tasks (passed or running) stay exactly as they are. Do NOT return them and do not
  reuse their ids. Your tasks may depend on them.
- Return replacement tasks for the failed task and all not-started tasks. You may split,
  merge, rename or re-scope them, change files or checks, and simplify the approach.
- The full plan (frozen + yours) must still satisfy every planner rule, including exactly
  one final task "integration" that depends on all others.
- Return ONLY a JSON object: {"tasks": [ ...replacement tasks... ]}
"""


class PlanningError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("planner could not produce a valid plan:\n- " + "\n- ".join(errors))
        self.errors = errors


class RepairReply(BaseModel):
    tasks: list[Task]


class Planner:
    def __init__(self, llm, model: str, trace: Trace):
        self.llm = llm
        self.model = model
        self.trace = trace
        self.usage = TokenUsage()
        self.usage_by_model: dict[str, TokenUsage] = {}

    async def make_plan(self, request: str) -> Plan:
        messages = [{"role": "user", "content": f"Coding request:\n{request}"}]
        errors: list[str] = []
        for planner_attempt in range(1, MAX_REPLANS + 2):
            reply_text = await self.ask(messages)
            plan, errors = parse_and_validate_plan(reply_text)
            if plan is not None:
                self.trace.write("plan", source="planner", planner_attempt=planner_attempt, plan=plan.model_dump())
                return plan
            self.trace.write("plan_rejected", planner_attempt=planner_attempt, errors=errors)
            messages.append({"role": "assistant", "content": reply_text})
            messages.append({"role": "user", "content": replan_message(errors)})
        raise PlanningError(errors)

    async def repair(self, request: RepairRequest) -> list[Task] | None:
        reply_text = await self.ask([{"role": "user", "content": repair_message(request)}])
        try:
            reply = RepairReply.model_validate_json(extract_json(reply_text))
        except (ValidationError, ValueError) as error:
            self.trace.write("repair_reply_invalid", error=str(error)[:2000])
            return None
        return reply.tasks

    async def ask(self, messages: list[dict]) -> str:
        response = await self.llm.complete(self.model, PLANNER_SYSTEM_PROMPT, messages, [])
        self.usage.add(response.usage)
        add_usage(self.usage_by_model, response.model or self.model, response.usage)
        return response.text


def parse_and_validate_plan(text: str) -> tuple[Plan | None, list[str]]:
    try:
        plan = Plan.model_validate_json(extract_json(text))
    except ValueError as error:  # ValidationError is a ValueError
        return None, [f"invalid JSON or schema: {short_error(error)}"]
    errors = validate_plan(plan)
    if len(errors) > 0:
        return None, errors
    return plan, []


def extract_json(text: str) -> str:
    """Take the outermost {...} block, which also strips ``` fences and stray prose."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    return text[start:end + 1]


def short_error(error: Exception) -> str:
    return str(error)[:1500]


def replan_message(errors: list[str]) -> str:
    lines = ["Your plan was rejected by the validator. Fix every error and return the full JSON plan again:"]
    for error in errors:
        lines.append(f"- {error}")
    return "\n".join(lines)


def repair_message(request: RepairRequest) -> str:
    parts = [
        REPAIR_INSTRUCTIONS,
        "## Current plan",
        json.dumps(request.plan.model_dump(), indent=1),
        "## Frozen tasks (with result summaries)",
    ]
    for task_id in request.frozen_task_ids:
        parts.append(f"- {task_id}: {request.summaries.get(task_id, '')[:300]}")
    parts.append(f"## Failed task: {request.failed_task_id}")
    parts.append("Last error:")
    parts.append(request.last_error[-3000:])
    parts.append("## Replaceable tasks (failed or not started)")
    parts.append(", ".join(request.replaceable_task_ids))
    return "\n".join(parts)
