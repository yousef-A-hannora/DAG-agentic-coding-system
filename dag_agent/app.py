"""One run of the agent: plan, (optionally) execute, report.

Shared by the command line (main.py) and the web interface (web.py).
Progress is written to trace.jsonl; `log` receives human-readable lines.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from dag_agent.checker import Checker
from dag_agent.config import Settings
from dag_agent.llm_client import LLMError, make_llm_client
from dag_agent.models import TokenUsage
from dag_agent.planner import Planner, PlanningError
from dag_agent.report import format_plan, format_summary
from dag_agent.sandbox import ensure_runner_image
from dag_agent.scheduler import Scheduler
from dag_agent.trace import Trace
from dag_agent.worker import Worker

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_SETUP_ERROR = 2


def new_run_id() -> str:
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


def run_paths(project_root: Path, settings: Settings, run_id: str) -> tuple[Path, Path]:
    """Return (workspace folder, trace file) for a run."""
    workspace = (project_root / settings.workspace_root / run_id).resolve()
    trace_path = project_root / "runs" / run_id / "trace.jsonl"
    return workspace, trace_path


async def run_agent(
    request: str,
    settings: Settings,
    project_root: Path,
    run_id: str,
    plan_only: bool = False,
    log: Callable[[str], None] = print,
) -> int:
    if not settings.has_api_key():
        log("No API key: LLM_API_KEY is empty. Copy .env.example to .env and set it.")
        return EXIT_SETUP_ERROR

    workspace, trace_path = run_paths(project_root, settings, run_id)
    workspace.mkdir(parents=True, exist_ok=True)
    trace = Trace(trace_path, run_id, secrets=[settings.api_key.get_secret_value()])
    trace.write("run_start", request=request, plan_only=plan_only, settings=public_settings(settings))
    log(f"Run {run_id}\n  workspace: {workspace}\n  trace:     {trace_path}\n")

    try:
        return await plan_and_execute(request, settings, project_root, run_id, plan_only, workspace, trace, log)
    except Exception as error:  # anything unexpected still ends the trace cleanly
        message = f"{type(error).__name__}: {error}"
        log(f"Run crashed: {message}")
        trace.write("run_end", status="crashed", error=message)
        return EXIT_FAILED


async def plan_and_execute(request, settings, project_root, run_id, plan_only, workspace, trace, log) -> int:
    try:
        llm = make_llm_client(settings)
    except LLMError as error:
        log(str(error))
        trace.write("run_end", status="setup_error", error=str(error))
        return EXIT_SETUP_ERROR

    planner = Planner(llm, settings.model_strong, trace)
    log(f"Planning with {settings.model_strong} ...")
    try:
        plan = await planner.make_plan(request)
    except PlanningError as error:
        log(str(error))
        trace.write("run_end", status="planning_failed", errors=error.errors, planner_tokens=planner.usage.model_dump(), planner_tokens_by_model=dump_usage(planner.usage_by_model))
        return EXIT_FAILED
    log(format_plan(plan, settings.model_names()))

    if plan_only:
        trace.write("run_end", status="plan_only", planner_tokens=planner.usage.model_dump(), planner_tokens_by_model=dump_usage(planner.usage_by_model))
        return EXIT_OK

    image_error = await ensure_runner_image(project_root / "docker" / "Dockerfile.runner")
    if image_error is not None:
        log(image_error)
        trace.write("run_end", status="sandbox_unavailable", error=image_error)
        return EXIT_SETUP_ERROR

    scheduler = Scheduler(
        plan=plan,
        run_worker=Worker(llm, settings, workspace, run_id).run,
        check_task=Checker(llm, settings, workspace, run_id).check,
        trace=trace,
        max_workers=settings.max_workers,
        model_names=settings.model_names(),
        repair=planner.repair,
    )
    log(f"\nRunning with up to {settings.max_workers} workers ...")
    result = await scheduler.run()

    log(format_summary(result, planner.usage_by_model))
    statuses = {}
    for task_id, status in result.statuses.items():
        statuses[task_id] = status.value
    trace.write(
        "run_end",
        status="success" if result.succeeded() else "failed",
        statuses=statuses,
        execution_order=result.execution_order,
        total_seconds=round(result.total_seconds, 2),
        retries=count_retries(result),
        repair_used=result.repair_used,
        planner_model=settings.model_strong,
        planner_tokens=planner.usage.model_dump(), planner_tokens_by_model=dump_usage(planner.usage_by_model),
        tokens_by_model=dump_usage(result.tokens_by_model),
    )
    return EXIT_OK if result.succeeded() else EXIT_FAILED


def dump_usage(totals: dict[str, TokenUsage]) -> dict:
    dumped = {}
    for model, usage in totals.items():
        dumped[model] = usage.model_dump()
    return dumped


def count_retries(result) -> int:
    retries = 0
    for record in result.attempts:
        if record.attempt > 1:
            retries += 1
    return retries


def public_settings(settings: Settings) -> dict:
    """Settings for the trace and the UI, without the API key."""
    models = {}
    for tier, name in settings.model_names().items():
        models[tier.value] = name
    return {
        "provider": settings.provider,
        "models": models,
        "fallback_models": settings.fallback_models(),
        "max_workers": settings.max_workers,
        "max_tool_calls": settings.max_tool_calls,
        "test_timeout_seconds": settings.test_timeout_seconds,
    }
