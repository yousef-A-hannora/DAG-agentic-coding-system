"""Run a validated plan: dependency order, a bounded worker pool, file locks
and the recovery ladder.

The scheduler knows nothing about LLMs. It is given three async callables:
  run_worker(task, tier, context) -> AttemptOutcome
  check_task(task)                -> CheckResult      (the only pass/fail judge)
  repair(request)                 -> list[Task] | None (optional, once per run)
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from dag_agent.model_choice import next_stronger, tier_for_score
from dag_agent.models import (
    AttemptOutcome,
    CheckResult,
    DependencySummary,
    ModelTier,
    Plan,
    Task,
    TaskRun,
    TaskStatus,
    TokenUsage,
    WorkerContext,
    add_usage,
)
from dag_agent.paths import normalize
from dag_agent.trace import Trace, now_iso
from dag_agent.validation import topological_order, validate_plan

MAX_ATTEMPTS = 3
SUMMARY_CHARS = 600
ERROR_CHARS = 4000

RunWorker = Callable[[Task, ModelTier, WorkerContext], Awaitable[AttemptOutcome]]
CheckTask = Callable[[Task], Awaitable[CheckResult]]


@dataclass
class RepairRequest:
    plan: Plan
    failed_task_id: str
    last_error: str
    frozen_task_ids: list[str]      # passed or running: may not change
    replaceable_task_ids: list[str]  # failed + not started: may be replaced
    summaries: dict[str, str]


RepairPlan = Callable[[RepairRequest], Awaitable[list[Task] | None]]


@dataclass
class AttemptRecord:
    task_id: str
    attempt: int
    tier: ModelTier
    model: str
    start: str
    end: str
    passed: bool
    error: str | None
    usage: TokenUsage
    tool_calls: int


@dataclass
class RunResult:
    statuses: dict[str, TaskStatus]
    execution_order: list[str] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)
    tokens_by_model: dict[str, TokenUsage] = field(default_factory=dict)
    total_seconds: float = 0.0
    repair_used: bool = False
    final_task_id: str = ""

    def succeeded(self) -> bool:
        for status in self.statuses.values():
            if status != TaskStatus.PASSED:
                return False
        return True


@dataclass
class FinishedAttempt:
    tier: ModelTier
    start: str
    end: str
    outcome: AttemptOutcome
    check: CheckResult


class Scheduler:
    def __init__(
        self,
        plan: Plan,
        run_worker: RunWorker,
        check_task: CheckTask,
        trace: Trace,
        max_workers: int = 3,
        model_names: dict[ModelTier, str] | None = None,
        repair: RepairPlan | None = None,
    ):
        self.plan = plan
        self.run_worker = run_worker
        self.check_task = check_task
        self.trace = trace
        self.max_workers = max(1, max_workers)
        self.model_names = model_names or {}
        self.repair = repair
        self.repair_used = False

        self.runs: dict[str, TaskRun] = {}
        self.order: list[str] = []
        self.running: dict[asyncio.Task, str] = {}
        self.result = RunResult(statuses={})
        self.load_plan(plan)

    # ------------------------------------------------------------ setup

    def load_plan(self, plan: Plan) -> None:
        self.plan = plan
        for task in plan.tasks:
            if task.id not in self.runs:
                self.runs[task.id] = TaskRun(task=task, tier=tier_for_score(task.score))
                self.trace_spec(task)
        self.order = topological_order(plan)

    def trace_spec(self, task: Task) -> None:
        tier = tier_for_score(task.score)
        self.trace.write(
            "subagent_spec",
            task_id=task.id,
            spec=task.subagent.model_dump(),
            score=task.score,
            tier=tier.value,
            model=self.model_name(tier),
        )

    def model_name(self, tier: ModelTier) -> str:
        return self.model_names.get(tier, tier.value)

    # ------------------------------------------------------------ main loop

    async def run(self) -> RunResult:
        started = time.monotonic()
        while True:
            self.update_blocked()
            self.start_ready_tasks()
            if len(self.running) == 0:
                break
            done, _pending = await asyncio.wait(self.running.keys(), return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                task_id = self.running.pop(finished)
                await self.handle_finished(task_id, finished.result())

        self.block_leftovers()
        self.result.total_seconds = time.monotonic() - started
        self.result.repair_used = self.repair_used
        self.result.statuses = self.current_statuses()
        self.result.final_task_id = self.order[-1] if self.order else ""
        return self.result

    def start_ready_tasks(self) -> None:
        for task_id in self.order:
            if len(self.running) >= self.max_workers:
                return
            run = self.runs[task_id]
            if not self.is_ready(run):
                continue
            if self.conflicts_with_running(run.task):
                continue
            self.start(run)

    def is_ready(self, run: TaskRun) -> bool:
        if run.status != TaskStatus.PENDING:
            return False
        for dep in run.task.deps:
            if self.runs[dep].status != TaskStatus.PASSED:
                return False
        return True

    def conflicts_with_running(self, task: Task) -> bool:
        wanted = normalized_set(task.files)
        for task_id in self.running.values():
            busy = normalized_set(self.runs[task_id].task.files)
            if len(wanted & busy) > 0:
                return True
        return False

    def start(self, run: TaskRun) -> None:
        run.status = TaskStatus.RUNNING
        run.attempts += 1
        self.set_status_traced(run, TaskStatus.RUNNING)
        if run.attempts == 1:
            self.result.execution_order.append(run.task.id)
        context = self.build_context(run)
        handle = asyncio.create_task(self.run_attempt(run.task, run.tier, context))
        self.running[handle] = run.task.id

    def build_context(self, run: TaskRun) -> WorkerContext:
        summaries = []
        for dep in run.task.deps:
            dep_run = self.runs[dep]
            summaries.append(
                DependencySummary(
                    task_id=dep,
                    title=dep_run.task.title,
                    files=dep_run.task.files,
                    summary=dep_run.result_summary,
                )
            )
        previous_error = run.last_error if run.attempts > 1 else None
        return WorkerContext(attempt=run.attempts, dependency_summaries=summaries, previous_error=previous_error)

    async def run_attempt(self, task: Task, tier: ModelTier, context: WorkerContext) -> FinishedAttempt:
        start = now_iso()
        try:
            outcome = await self.run_worker(task, tier, context)
        except Exception as error:  # a crashed worker is a failed attempt, not a crashed run
            outcome = AttemptOutcome(error=f"worker crashed: {type(error).__name__}: {error}")
        try:
            check = await self.check_task(task)
        except Exception as error:
            check = CheckResult(passed=False, output=f"check crashed: {type(error).__name__}: {error}")
        return FinishedAttempt(tier=tier, start=start, end=now_iso(), outcome=outcome, check=check)

    # ------------------------------------------------------------ results and recovery

    async def handle_finished(self, task_id: str, finished: FinishedAttempt) -> None:
        run = self.runs[task_id]
        error = None if finished.check.passed else describe_failure(finished)
        self.record_attempt(run, finished, error)

        if finished.check.passed:
            run.result_summary = finished.outcome.final_message[:SUMMARY_CHARS]
            self.set_status_traced(run, TaskStatus.PASSED)
            return

        run.last_error = error
        if run.attempts == 1:
            self.retry(run, run.tier, "retry with same model and the error output")
            return
        if run.attempts == 2:
            stronger = next_stronger(run.tier)
            if stronger is None:
                self.retry(run, run.tier, "already on the strongest model, retry on it")
            else:
                self.retry(run, stronger, "escalate to a stronger model")
            return

        repaired = await self.try_repair(run)
        if not repaired:
            self.mark_failed(run)

    def retry(self, run: TaskRun, tier: ModelTier, reason: str) -> None:
        run.tier = tier
        run.status = TaskStatus.PENDING
        self.trace.write(
            "retry",
            task_id=run.task.id,
            next_attempt=run.attempts + 1,
            tier=tier.value,
            model=self.model_name(tier),
            reason=reason,
        )

    def mark_failed(self, run: TaskRun) -> None:
        self.set_status_traced(run, TaskStatus.FAILED)
        self.update_blocked()

    def record_attempt(self, run: TaskRun, finished: FinishedAttempt, error: str | None) -> None:
        model = self.model_name(finished.tier)
        record = AttemptRecord(
            task_id=run.task.id,
            attempt=run.attempts,
            tier=finished.tier,
            model=model,
            start=finished.start,
            end=finished.end,
            passed=finished.check.passed,
            error=error,
            usage=finished.outcome.usage,
            tool_calls=finished.outcome.tool_calls,
        )
        self.result.attempts.append(record)
        for answering_model, usage in finished.outcome.usage_by_model.items():
            add_usage(self.result.tokens_by_model, answering_model, usage)
        if finished.check.model:
            add_usage(self.result.tokens_by_model, finished.check.model, finished.check.usage)

        self.trace.write(
            "attempt",
            task_id=run.task.id,
            attempt=run.attempts,
            tier=finished.tier.value,
            model=model,
            start=finished.start,
            end=finished.end,
            result="passed" if finished.check.passed else "failed",
            error=error,
            answered_by=list(finished.outcome.usage_by_model),
            worker_error=finished.outcome.error,
            tokens={"input": finished.outcome.usage.input_tokens, "output": finished.outcome.usage.output_tokens},
            tool_calls=finished.outcome.tool_calls,
            files_written=finished.outcome.files_written,
            worker_message=finished.outcome.final_message[:SUMMARY_CHARS],
            check_output=finished.check.output[:ERROR_CHARS],
            reviewer_model=finished.check.model or None,
            reviewer_tokens={"input": finished.check.usage.input_tokens, "output": finished.check.usage.output_tokens},
        )

    async def try_repair(self, run: TaskRun) -> bool:
        """Ask for a repaired DAG once per run. Returns True if it was applied."""
        if self.repair is None or self.repair_used or run.repaired:
            return False
        self.repair_used = True
        request = self.build_repair_request(run)
        self.trace.write("repair_requested", task_id=run.task.id, replaceable=request.replaceable_task_ids)

        try:
            replacements = await self.repair(request)
        except Exception as error:
            self.trace.write("repair", task_id=run.task.id, accepted=False, errors=[f"repair crashed: {error}"])
            return False
        if not replacements:
            self.trace.write("repair", task_id=run.task.id, accepted=False, errors=["planner returned no tasks"])
            return False

        new_plan = self.merge_repair(request, replacements)
        errors = validate_plan(new_plan)
        if len(errors) > 0:
            self.trace.write("repair", task_id=run.task.id, accepted=False, errors=errors)
            return False

        self.apply_repair(request, new_plan)
        self.trace.write(
            "repair",
            task_id=run.task.id,
            accepted=True,
            replacement_tasks=[task.model_dump() for task in replacements],
        )
        self.trace.write("plan", source="repair", plan=new_plan.model_dump())
        return True

    def build_repair_request(self, failed: TaskRun) -> RepairRequest:
        frozen = []
        replaceable = []
        summaries = {}
        for task_id in self.order:
            run = self.runs[task_id]
            if task_id == failed.task.id or run.status == TaskStatus.PENDING:
                replaceable.append(task_id)
            elif run.status in (TaskStatus.PASSED, TaskStatus.RUNNING):
                frozen.append(task_id)
                summaries[task_id] = run.result_summary
        return RepairRequest(
            plan=self.plan,
            failed_task_id=failed.task.id,
            last_error=failed.last_error or "",
            frozen_task_ids=frozen,
            replaceable_task_ids=replaceable,
            summaries=summaries,
        )

    def merge_repair(self, request: RepairRequest, replacements: list[Task]) -> Plan:
        kept = []
        for task in self.plan.tasks:
            if task.id in request.frozen_task_ids:
                kept.append(task)
        return Plan(summary=self.plan.summary, tasks=kept + replacements)

    def apply_repair(self, request: RepairRequest, new_plan: Plan) -> None:
        for task_id in request.replaceable_task_ids:
            old_run = self.runs.pop(task_id)
            self.trace.write("task_state", task_id=task_id, status="replaced", previous=old_run.status.value)
        self.load_plan(new_plan)
        for task in new_plan.tasks:
            if task.id not in request.frozen_task_ids:
                self.runs[task.id].repaired = True

    # ------------------------------------------------------------ status helpers

    def update_blocked(self) -> None:
        changed = True
        while changed:
            changed = False
            for task_id in self.order:
                run = self.runs[task_id]
                if run.status != TaskStatus.PENDING:
                    continue
                if self.has_broken_dep(run):
                    self.set_status_traced(run, TaskStatus.BLOCKED)
                    changed = True

    def has_broken_dep(self, run: TaskRun) -> bool:
        for dep in run.task.deps:
            if self.runs[dep].status in (TaskStatus.FAILED, TaskStatus.BLOCKED):
                return True
        return False

    def block_leftovers(self) -> None:
        for task_id in self.order:
            run = self.runs[task_id]
            if run.status == TaskStatus.PENDING:
                self.set_status_traced(run, TaskStatus.BLOCKED)

    def set_status_traced(self, run: TaskRun, status: TaskStatus) -> None:
        run.status = status
        self.trace.write("task_state", task_id=run.task.id, status=status.value, attempt=run.attempts)

    def current_statuses(self) -> dict[str, TaskStatus]:
        statuses = {}
        for task_id in self.order:
            statuses[task_id] = self.runs[task_id].status
        return statuses


def normalized_set(paths: list[str]) -> set[str]:
    result = set()
    for path in paths:
        result.add(normalize(path))
    return result


def describe_failure(finished: FinishedAttempt) -> str:
    parts = []
    if finished.outcome.error:
        parts.append(f"Worker error: {finished.outcome.error}")
    parts.append(f"Check output:\n{finished.check.output}")
    text = "\n".join(parts)
    return text[-ERROR_CHARS:]
