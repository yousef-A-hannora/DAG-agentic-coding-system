"""Produce a run with the FAKE LLM, for the web-interface tests and for checking
the UI without an API key. Its trace is marked "fake_llm": true in run_start.
It is never a real demo trace.
"""

import asyncio
from pathlib import Path

from dag_agent.models import AcceptanceCheck, Plan
from dag_agent.scheduler import Scheduler
from dag_agent.trace import Trace
from dag_agent.worker import Worker
from tests.fake_llm import Behaviour, FakeLLM
from tests.helpers import MODEL_NAMES, FakeChecker, fake_settings, files_by_task, make_final_task, make_task


def fake_plan() -> Plan:
    styles = make_task("styles", files=["static/style.css"], score=2)
    styles.title = "Shared stylesheet"
    db = make_task("db_layer", files=["db.txt"], score=4)
    db.title = "SQLite user store"
    auth = make_task("auth_routes", deps=["db_layer"], files=["auth.txt"], score=7)
    auth.title = "Login and sign-up routes"
    pages = make_task("info_page", deps=["styles"], files=["templates/info.html"], score=3)
    pages.title = "Info page template"
    pages.acceptance_check = AcceptanceCheck(kind="review", criteria="page explains the site")
    final = make_final_task(["auth_routes", "info_page"], task_id="integration")
    return Plan(summary="FAKE LLM run: Flask app with auth and an info page.", tasks=[styles, db, auth, pages, final])


def fake_script(delay: float) -> dict:
    return {
        "styles": [Behaviour(delay=delay)],
        "db_layer": [Behaviour(delay=delay * 1.5)],
        "auth_routes": [Behaviour(content="FAIL", delay=delay), Behaviour(delay=delay * 1.2)],
        "info_page": [Behaviour(delay=delay * 0.8)],
        "integration": [Behaviour(delay=delay)],
    }


async def build_fake_run(project_root: Path, run_id: str, delay: float = 0.05) -> None:
    workspace = project_root / "workspace" / run_id
    workspace.mkdir(parents=True, exist_ok=True)
    trace = Trace(project_root / "runs" / run_id / "trace.jsonl", run_id)
    plan = fake_plan()
    trace.write("run_start", request="Make a website with a UI, login/sign up, and an info page", plan_only=False, fake_llm=True)
    await asyncio.sleep(delay)
    trace.write("plan", source="planner", planner_attempt=1, plan=plan.model_dump())

    llm = FakeLLM(files_by_task=files_by_task(plan), script=fake_script(delay))
    scheduler = Scheduler(
        plan=plan,
        run_worker=Worker(llm, fake_settings(), workspace, run_id).run,
        check_task=FakeChecker(workspace),
        trace=trace,
        max_workers=3,
        model_names=MODEL_NAMES,
    )
    result = await scheduler.run()
    statuses = {}
    for task_id, status in result.statuses.items():
        statuses[task_id] = status.value
    tokens = {}
    for model, usage in result.tokens_by_model.items():
        tokens[model] = usage.model_dump()
    trace.write(
        "run_end",
        status="success" if result.succeeded() else "failed",
        statuses=statuses,
        execution_order=result.execution_order,
        total_seconds=round(result.total_seconds, 2),
        retries=1,
        repair_used=False,
        planner_model="fake-strong",
        planner_tokens={"input_tokens": 900, "output_tokens": 1500},
        tokens_by_model=tokens,
    )
