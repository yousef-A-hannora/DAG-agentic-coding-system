"""A worker builds an agent from a SubagentSpec and runs its tool loop.

It gets only the tools in the spec, short summaries of its dependencies, and
(on retries) the previous check output. Its "I'm done" message is reported but
never trusted: the checker decides.
"""

from pathlib import Path

from dag_agent.config import Settings
from dag_agent.models import AttemptOutcome, ModelTier, Task, TokenUsage, WorkerContext, add_usage
from dag_agent.tools import ToolError, Toolbox

WORKER_FOOTER = """

## Your assignment
TASK_ID: {task_id}
Title: {title}

{description}

## Rules
- You may write ONLY these files (relative to the project root): {files}
- Always write complete file contents with write_file (no partial edits).
- Environment: Python 3.12, Flask 3, Werkzeug, Jinja2, sqlite3, pytest. No network, no pip install.
- Tests run from the project root with `python -m pytest`, so top-level modules import directly.
- Acceptance check (run by the system after you finish, not by you claiming success):
  {check}
- You have at most {max_calls} tool calls. Work efficiently: read what you need, write, test, fix.
- If you write CSS: every class in the CSS must appear in a class="..." attribute of your HTML
  (".nav" does not match the <nav> tag). Unused CSS classes fail the check automatically.
  Style the navigation, page container, forms, buttons and messages, on every page.
- When finished, reply with a short summary (no tool call): files written, public functions/routes/templates
  you provide, and anything later tasks must know. Keep it under 120 words.
"""


class Worker:
    def __init__(self, llm, settings: Settings, workspace: Path, run_id: str):
        self.llm = llm
        self.settings = settings
        self.workspace = workspace
        self.run_id = run_id

    async def run(self, task: Task, tier: ModelTier, context: WorkerContext) -> AttemptOutcome:
        model = self.settings.model_names()[tier]
        toolbox = Toolbox(self.workspace, task, self.settings.test_timeout_seconds, f"dag-{self.run_id}-a{context.attempt}")
        system = build_system_prompt(task, self.settings.max_tool_calls)
        messages = [{"role": "user", "content": build_user_message(task, context)}]
        usage = {}  # model name -> TokenUsage
        calls_used = 0

        try:
            while True:
                response = await self.llm.complete(model, system, messages, toolbox.schemas())
                add_usage(usage, response.model or model, response.usage)
                messages.append(assistant_message(response))
                if len(response.tool_calls) == 0:
                    return outcome(response.text, toolbox, calls_used, usage, None)
                for call in response.tool_calls:
                    if calls_used >= self.settings.max_tool_calls:
                        break  # strict limit, even inside one batch of parallel calls
                    calls_used += 1
                    messages.append(await run_tool(toolbox, call))
                if calls_used >= self.settings.max_tool_calls:
                    error = f"tool-call limit of {self.settings.max_tool_calls} reached"
                    return outcome("(stopped: tool-call limit reached)", toolbox, calls_used, usage, error)
        except Exception as error:  # API errors etc.: a failed attempt that keeps its usage
            return outcome("", toolbox, calls_used, usage, f"{type(error).__name__}: {error}")


def build_system_prompt(task: Task, max_calls: int) -> str:
    check = task.acceptance_check
    if check.kind == "tests":
        check_text = f"`{check.command}` must exit with code 0 (and must collect at least one test)."
    else:
        check_text = f"A reviewer will confirm: {check.criteria}"
    footer = WORKER_FOOTER.format(
        task_id=task.id,
        title=task.title,
        description=task.description,
        files=", ".join(task.files) or "(none - read-only task)",
        check=check_text,
        max_calls=max_calls,
    )
    return task.subagent.system_prompt + footer


def build_user_message(task: Task, context: WorkerContext) -> str:
    parts = [f"Start task {task.id} (attempt {context.attempt})."]
    if len(context.dependency_summaries) > 0:
        parts.append("\nFinished dependencies (read their files if you need details):")
        for dep in context.dependency_summaries:
            parts.append(f"- {dep.task_id} ({dep.title}); files: {', '.join(dep.files) or '-'}")
            if dep.summary:
                parts.append(f"  summary: {dep.summary}")
    if context.previous_error:
        parts.append("\nYour previous attempt FAILED the acceptance check. Fix the cause. Output:")
        parts.append(context.previous_error)
    return "\n".join(parts)


def assistant_message(response) -> dict:
    calls = []
    for call in response.tool_calls:
        calls.append(call.model_dump())
    return {"role": "assistant", "content": response.text, "tool_calls": calls, "raw": response.raw}


async def run_tool(toolbox: Toolbox, call) -> dict:
    try:
        result = await toolbox.call(call.name, call.arguments)
        is_error = False
    except ToolError as error:
        result = f"ERROR: {error}"
        is_error = True
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result, "is_error": is_error}


def outcome(text: str, toolbox: Toolbox, calls_used: int, usage: dict[str, TokenUsage], error: str | None) -> AttemptOutcome:
    total = TokenUsage()
    for model_usage in usage.values():
        total.add(model_usage)
    return AttemptOutcome(
        final_message=text,
        files_written=list(toolbox.files_written),
        tool_calls=calls_used,
        usage=total,
        usage_by_model=usage,
        error=error,
    )
