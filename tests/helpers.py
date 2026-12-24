"""Shared helpers for scheduler tests: plan builders, a fake checker, and a
scheduler wired to the real Worker driven by the fake LLM.
"""

from pathlib import Path

from dag_agent.models import (
    AcceptanceCheck,
    CheckResult,
    ModelTier,
    Plan,
    SubagentSpec,
    Task,
)
from dag_agent.config import Settings
from dag_agent.scheduler import Scheduler
from dag_agent.worker import Worker
from dag_agent.trace import Trace
from tests.fake_llm import FakeLLM

MODEL_NAMES = {
    ModelTier.FAST: "fake-fast",
    ModelTier.MEDIUM: "fake-medium",
    ModelTier.STRONG: "fake-strong",
}


def make_task(task_id: str, deps: list[str] | None = None, files: list[str] | None = None, score: int = 3) -> Task:
    if files is None:
        files = [f"{task_id}.txt"]
    return Task(
        id=task_id,
        title=f"Task {task_id}",
        description=f"Do {task_id}",
        deps=deps or [],
        score=score,
        files=files,
        acceptance_check=AcceptanceCheck(kind="review", criteria="file says ok"),
        subagent=SubagentSpec(name=f"{task_id}_agent", system_prompt=f"You do {task_id}.", tools=["write_file"]),
    )


def make_final_task(deps: list[str], task_id: str = "final") -> Task:
    return Task(
        id=task_id,
        title="Merge and end-to-end test",
        description="Run everything",
        deps=deps,
        score=3,
        files=["tests/test_e2e.py"],
        acceptance_check=AcceptanceCheck(kind="tests", command="pytest -q tests/test_e2e.py"),
        subagent=SubagentSpec(name="integrator", system_prompt="You merge.", tools=["write_file", "run_tests"]),
    )


def fake_settings() -> Settings:
    return Settings(model_fast="fake-fast", model_medium="fake-medium", model_strong="fake-strong", max_tool_calls=10)


def files_by_task(plan: Plan) -> dict[str, list[str]]:
    result = {}
    for task in plan.tasks:
        result[task.id] = task.files
    return result


class FakeChecker:
    """Passes a task when every declared file exists and none contains 'FAIL'."""

    def __init__(self, workspace: Path):
        self.workspace = workspace

    async def __call__(self, task: Task) -> CheckResult:
        report = []
        for path in task.files:
            full = self.workspace / path
            if not full.exists():
                return CheckResult(passed=False, output=f"missing file {path}")
            text = full.read_text()
            report.append(f"{path}: {text.strip()}")
            if "FAIL" in text:
                return CheckResult(passed=False, output=f"FAIL found in {path}: {text.strip()}")
        return CheckResult(passed=True, output="\n".join(report))


def build_scheduler(plan: Plan, tmp_path: Path, script=None, max_workers: int = 3, repair=None):
    llm = FakeLLM(files_by_task=files_by_task(plan), script=script or {})
    trace = Trace(tmp_path / "trace.jsonl", run_id="test")
    worker = Worker(llm, fake_settings(), tmp_path, run_id="test")
    scheduler = Scheduler(
        plan=plan,
        run_worker=worker.run,
        check_task=FakeChecker(tmp_path),
        trace=trace,
        max_workers=max_workers,
        model_names=MODEL_NAMES,
        repair=repair,
    )
    return scheduler, llm, trace
