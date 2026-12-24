"""Scheduler tests. They use the fake LLM and fake checker: no API key, no Docker."""

import asyncio
from datetime import datetime

from dag_agent.models import ModelTier, Plan, TaskStatus, WorkerContext
from dag_agent.worker import Worker
from tests.fake_llm import Behaviour, FakeLLM
from tests.helpers import build_scheduler, fake_settings, make_final_task, make_task


def run(scheduler):
    return asyncio.run(scheduler.run())


def attempt_times(trace, task_id: str) -> list[tuple[datetime, datetime]]:
    times = []
    for record in trace.events_of("attempt"):
        if record["task_id"] == task_id:
            times.append((datetime.fromisoformat(record["start"]), datetime.fromisoformat(record["end"])))
    return times


def overlapped(first, second) -> bool:
    first_start, first_end = first
    second_start, second_end = second
    return first_start < second_end and second_start < first_end


def models_used(llm, task_id: str) -> list[str]:
    models = []
    for call in llm.calls_for(task_id):
        models.append(call.model)
    return models


# ---------------------------------------------------------------- ordering and parallelism


def test_dependency_order(tmp_path):
    plan = Plan(tasks=[
        make_task("a"),
        make_task("b", deps=["a"]),
        make_task("c", deps=["b"]),
        make_final_task(["c"]),
    ])
    scheduler, llm, trace = build_scheduler(plan, tmp_path)

    result = run(scheduler)

    assert result.execution_order == ["a", "b", "c", "final"]
    assert attempt_times(trace, "a")[0][1] <= attempt_times(trace, "b")[0][0]
    assert attempt_times(trace, "b")[0][1] <= attempt_times(trace, "c")[0][0]
    assert result.succeeded()


def test_dependency_summary_is_passed_to_dependents(tmp_path):
    plan = Plan(tasks=[make_task("a"), make_task("b", deps=["a"]), make_final_task(["b"])])
    scheduler, llm, trace = build_scheduler(plan, tmp_path)

    run(scheduler)

    assert "summary: a done" in llm.calls_for("b")[0].first_user_message


def test_independent_tasks_run_in_parallel(tmp_path):
    plan = Plan(tasks=[make_task("a"), make_task("b"), make_final_task(["a", "b"])])
    script = {"a": [Behaviour(delay=0.3)], "b": [Behaviour(delay=0.3)]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    assert overlapped(attempt_times(trace, "a")[0], attempt_times(trace, "b")[0])
    assert llm.peak_active == 2
    assert result.total_seconds < 0.55  # sequential would be >= 0.6
    assert result.succeeded()


def test_worker_limit_is_respected(tmp_path):
    workers = []
    for index in range(6):
        workers.append(make_task(f"w{index}"))
    plan = Plan(tasks=workers + [make_final_task([task.id for task in workers])])
    script = {}
    for task in workers:
        script[task.id] = [Behaviour(delay=0.1)]
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script, max_workers=2)

    result = run(scheduler)

    assert llm.peak_active == 2
    assert result.succeeded()


def test_tasks_with_overlapping_files_never_run_together(tmp_path):
    plan = Plan(tasks=[
        make_task("a", files=["shared.py", "a.py"]),
        make_task("b", files=["./shared.py", "b.py"]),  # same file, different spelling
        make_task("c"),
        make_final_task(["a", "b", "c"]),
    ])
    script = {"a": [Behaviour(delay=0.2)], "b": [Behaviour(delay=0.2)], "c": [Behaviour(delay=0.2)]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script, max_workers=3)

    result = run(scheduler)

    assert not overlapped(attempt_times(trace, "a")[0], attempt_times(trace, "b")[0])
    assert overlapped(attempt_times(trace, "a")[0], attempt_times(trace, "c")[0])
    assert result.succeeded()


# ---------------------------------------------------------------- recovery ladder


def test_retry_uses_same_model_and_sees_the_error(tmp_path):
    plan = Plan(tasks=[make_task("a", score=5), make_final_task(["a"])])
    script = {"a": [Behaviour(content="FAIL"), Behaviour(content="ok")]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    assert models_used(llm, "a") == ["fake-medium", "fake-medium"]
    assert "FAIL found in a.txt" in llm.calls_for("a")[1].first_user_message
    assert result.statuses["a"] == TaskStatus.PASSED
    assert len(trace.events_of("retry")) == 1


def test_third_attempt_escalates_to_stronger_model(tmp_path):
    plan = Plan(tasks=[make_task("a", score=2), make_final_task(["a"])])
    script = {"a": [Behaviour(content="FAIL"), Behaviour(content="FAIL"), Behaviour(content="ok")]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    assert models_used(llm, "a") == ["fake-fast", "fake-fast", "fake-medium"]
    assert result.statuses["a"] == TaskStatus.PASSED


def test_strong_model_retries_on_strong(tmp_path):
    plan = Plan(tasks=[make_task("a", score=9), make_final_task(["a"])])
    script = {"a": [Behaviour(content="FAIL"), Behaviour(content="FAIL"), Behaviour(content="ok")]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    assert models_used(llm, "a") == ["fake-strong", "fake-strong", "fake-strong"]
    assert result.statuses["a"] == TaskStatus.PASSED


def test_worker_crash_counts_as_failed_attempt(tmp_path):
    plan = Plan(tasks=[make_task("a"), make_final_task(["a"])])
    script = {"a": [Behaviour(crash=True), Behaviour(content="ok")]}
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    first_attempt = trace.events_of("attempt")[0]
    assert "Worker error: RuntimeError: fake LLM crash for a" in first_attempt["error"]
    assert result.statuses["a"] == TaskStatus.PASSED


def test_failed_task_blocks_dependents_but_independent_tasks_finish(tmp_path):
    plan = Plan(tasks=[
        make_task("a"),
        make_task("b", deps=["a"]),
        make_task("c"),
        make_task("d", deps=["c"]),
        make_final_task(["b", "d"]),
    ])
    script = {"a": [Behaviour(content="FAIL")]}  # fails on every attempt
    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script)

    result = run(scheduler)

    assert result.statuses["a"] == TaskStatus.FAILED
    assert result.statuses["b"] == TaskStatus.BLOCKED
    assert result.statuses["final"] == TaskStatus.BLOCKED
    assert result.statuses["c"] == TaskStatus.PASSED
    assert result.statuses["d"] == TaskStatus.PASSED
    assert len(llm.calls_for("a")) == 3
    assert len(llm.calls_for("b")) == 0
    assert not result.succeeded()


def test_tokens_are_counted_per_model(tmp_path):
    plan = Plan(tasks=[make_task("a", score=2), make_task("b", score=6), make_final_task(["a", "b"])])
    scheduler, llm, trace = build_scheduler(plan, tmp_path)

    result = run(scheduler)

    assert result.tokens_by_model["fake-fast"].input_tokens == 240   # a + final, 120 each
    assert result.tokens_by_model["fake-medium"].output_tokens == 55


# ---------------------------------------------------------------- planner repair (failure 3)


def repair_plan_fixture():
    return Plan(tasks=[
        make_task("a"),
        make_task("b", deps=["a"]),
        make_task("c"),
        make_final_task(["b", "c"]),
    ])


def test_repair_replaces_unfinished_part_once(tmp_path):
    plan = repair_plan_fixture()
    script = {"a": [Behaviour(content="FAIL")], "c": [Behaviour(delay=0.01)]}
    requests = []
    holder = {}

    async def repair(request):
        requests.append(request)
        replacements = [
            make_task("a2", files=["a2.txt"]),
            make_task("b", deps=["a2"]),
            make_final_task(["b", "c"]),
        ]
        holder["llm"].files_by_task["a2"] = ["a2.txt"]
        return replacements

    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script, repair=repair)
    holder["llm"] = llm

    result = run(scheduler)

    assert len(requests) == 1
    assert requests[0].failed_task_id == "a"
    assert "c" in requests[0].frozen_task_ids
    assert sorted(requests[0].replaceable_task_ids) == ["a", "b", "final"]
    assert "a" not in result.statuses
    assert result.statuses == {
        "c": TaskStatus.PASSED, "a2": TaskStatus.PASSED, "b": TaskStatus.PASSED, "final": TaskStatus.PASSED,
    }
    assert trace.events_of("repair")[0]["accepted"] is True
    assert result.repair_used


def test_repair_is_used_only_once_per_run(tmp_path):
    plan = repair_plan_fixture()
    script = {"a": [Behaviour(content="FAIL")], "a2": [Behaviour(content="FAIL")]}
    calls = []
    holder = {}

    async def repair(request):
        calls.append(request.failed_task_id)
        holder["llm"].files_by_task["a2"] = ["a2.txt"]
        return [make_task("a2", files=["a2.txt"]), make_task("b", deps=["a2"]), make_final_task(["b", "c"])]

    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script, repair=repair)
    holder["llm"] = llm

    result = run(scheduler)

    assert calls == ["a"]
    assert len(llm.calls_for("a2")) == 3  # full retry ladder, then no second repair
    assert result.statuses["a2"] == TaskStatus.FAILED
    assert result.statuses["b"] == TaskStatus.BLOCKED
    assert result.statuses["final"] == TaskStatus.BLOCKED
    assert result.statuses["c"] == TaskStatus.PASSED


def test_invalid_repair_is_rejected_and_task_fails(tmp_path):
    plan = repair_plan_fixture()
    script = {"a": [Behaviour(content="FAIL")]}

    async def repair(request):
        # Reuses a frozen id ("c") and creates a cycle: both must be caught by validation.
        return [make_task("c"), make_task("b", deps=["final"]), make_final_task(["b"])]

    scheduler, llm, trace = build_scheduler(plan, tmp_path, script=script, repair=repair)

    result = run(scheduler)

    rejected = trace.events_of("repair")[0]
    assert rejected["accepted"] is False
    assert "duplicate task id: 'c'" in rejected["errors"]
    assert result.statuses["a"] == TaskStatus.FAILED
    assert result.statuses["b"] == TaskStatus.BLOCKED
    assert result.statuses["c"] == TaskStatus.PASSED


def test_tool_call_limit_ends_attempt(tmp_path):
    files = []
    for index in range(12):
        files.append(f"f{index}.txt")
    plan = Plan(tasks=[make_task("a", files=files), make_final_task(["a"])])
    scheduler, llm, trace = build_scheduler(plan, tmp_path)  # fake_settings: max_tool_calls=10

    run(scheduler)

    first = trace.events_of("attempt")[0]
    assert first["tool_calls"] == 10  # strict, even though the model asked for 12 in one batch
    assert first["worker_error"] == "tool-call limit of 10 reached"
    assert first["result"] == "failed"  # f10.txt and f11.txt were never written
    assert "f10.txt does not exist" in first["error"] or "missing file f10.txt" in first["error"]


def test_tokens_and_trace_name_the_model_that_really_answered(tmp_path):
    class FallbackLLM(FakeLLM):
        async def complete(self, model, system, messages, tools):
            response = await super().complete(model, system, messages, tools)
            response.model = "backup-model"
            return response

    task = make_task("a")
    llm = FallbackLLM(files_by_task={"a": task.files})
    worker = Worker(llm, fake_settings(), tmp_path, "r")
    outcome = asyncio.run(worker.run(task, ModelTier.FAST, WorkerContext(attempt=1)))
    assert list(outcome.usage_by_model) == ["backup-model"]
    assert outcome.usage.input_tokens == 120
