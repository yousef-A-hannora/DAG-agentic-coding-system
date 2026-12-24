"""Human-readable output: the DAG for --plan-only, and the end-of-run summary."""

from dag_agent.model_choice import tier_for_score
from dag_agent.models import ModelTier, Plan, TaskStatus, TokenUsage, add_usage
from dag_agent.scheduler import RunResult
from dag_agent.validation import topological_order


def format_plan(plan: Plan, model_names: dict[ModelTier, str]) -> str:
    by_id = {}
    for task in plan.tasks:
        by_id[task.id] = task

    lines = ["PLAN", "=" * 70]
    if plan.summary:
        lines.append(plan.summary)
        lines.append("")
    for level_number, level in enumerate(plan_levels(plan), start=1):
        lines.append(f"Level {level_number} (can run in parallel):")
        for task_id in level:
            task = by_id[task_id]
            tier = tier_for_score(task.score)
            deps = ", ".join(task.deps) if task.deps else "-"
            check = task.acceptance_check.command or f"review: {task.acceptance_check.criteria}"
            lines.append(f"  [{task.id}] {task.title}")
            lines.append(f"      score {task.score} -> {tier.value} ({model_names.get(tier, tier.value)})")
            lines.append(f"      deps: {deps}")
            lines.append(f"      files: {', '.join(task.files) or '-'}")
            lines.append(f"      check: {check}")
            lines.append(f"      subagent: {task.subagent.name}  tools: {', '.join(task.subagent.tools)}")
        lines.append("")
    lines.append("Edges:")
    for task in plan.tasks:
        for dep in task.deps:
            lines.append(f"  {dep} --> {task.id}")
    return "\n".join(lines)


def plan_levels(plan: Plan) -> list[list[str]]:
    """Group tasks by depth: level 1 has no deps, level n depends on levels < n."""
    by_id = {}
    for task in plan.tasks:
        by_id[task.id] = task
    depth = {}
    for task_id in topological_order(plan):
        deepest_dep = 0
        for dep in by_id[task_id].deps:
            deepest_dep = max(deepest_dep, depth[dep])
        depth[task_id] = deepest_dep + 1

    levels: list[list[str]] = []
    for task_id in topological_order(plan):
        while len(levels) < depth[task_id]:
            levels.append([])
        levels[depth[task_id] - 1].append(task_id)
    return levels


def format_summary(result: RunResult, planner_usage: dict[str, TokenUsage]) -> str:
    lines = ["", "RUN SUMMARY", "=" * 70]

    lines.append("Execution order (by first start):")
    for position, task_id in enumerate(result.execution_order, start=1):
        lines.append(f"  {position}. {task_id}  [{result.statuses.get(task_id, TaskStatus.PENDING).value}]")

    lines.append("")
    lines.append("Attempts:")
    for record in result.attempts:
        outcome = "PASS" if record.passed else "FAIL"
        lines.append(
            f"  {record.task_id:<24} #{record.attempt} {record.model:<22} {outcome}  "
            f"tools={record.tool_calls} tokens={record.usage.input_tokens}/{record.usage.output_tokens}"
        )

    lines.append("")
    lines.append(f"Retries: {count_retries(result)}   Repair used: {'yes' if result.repair_used else 'no'}")

    lines.append("")
    lines.append("Tokens per model (input / output):")
    totals: dict[str, TokenUsage] = {}
    for source in (result.tokens_by_model, planner_usage):
        for model, usage in source.items():
            add_usage(totals, model, usage)
    for model, usage in totals.items():
        lines.append(f"  {model:<24} {usage.input_tokens:>9} / {usage.output_tokens:>8}")

    lines.append("")
    lines.append(f"Total time: {result.total_seconds:.1f}s")

    failed = tasks_with_status(result, TaskStatus.FAILED)
    blocked = tasks_with_status(result, TaskStatus.BLOCKED)
    if len(failed) == 0 and len(blocked) == 0:
        lines.append("Result: SUCCESS - every task passed its check.")
    else:
        lines.append("Result: FAILED")
        lines.append(f"  failed:  {', '.join(failed) or '-'}")
        lines.append(f"  blocked: {', '.join(blocked) or '-'}")
        for record in last_errors(result, failed):
            lines.append(f"  last error of {record.task_id}:")
            for error_line in (record.error or "").splitlines()[-15:]:
                lines.append(f"    {error_line}")
    return "\n".join(lines)


def count_retries(result: RunResult) -> int:
    retries = 0
    for record in result.attempts:
        if record.attempt > 1:
            retries += 1
    return retries


def tasks_with_status(result: RunResult, status: TaskStatus) -> list[str]:
    matching = []
    for task_id, task_status in result.statuses.items():
        if task_status == status:
            matching.append(task_id)
    return matching


def last_errors(result: RunResult, task_ids: list[str]) -> list:
    latest = {}
    for record in result.attempts:
        if record.task_id in task_ids:
            latest[record.task_id] = record
    return list(latest.values())
