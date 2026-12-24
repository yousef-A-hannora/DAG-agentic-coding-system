"""Validate a plan. Every check returns a list of human-readable error strings.

An empty list means the plan is valid. The errors are sent back to the planner.
"""

from dag_agent.models import KNOWN_TOOLS, Plan, Task
from dag_agent.paths import is_inside, normalize, unsafe_reason
from dag_agent.sandbox import CommandNotAllowed, parse_allowed_command


def validate_plan(plan: Plan) -> list[str]:
    errors = []
    if len(plan.tasks) == 0:
        return ["plan has no tasks"]

    errors.extend(check_duplicate_ids(plan))
    errors.extend(check_deps_exist(plan))
    errors.extend(check_tools(plan))
    errors.extend(check_file_paths(plan))
    errors.extend(check_write_permissions(plan))
    if len(errors) > 0:
        # Graph checks below assume ids and deps are sane.
        return errors

    errors.extend(check_cycles(plan))
    if len(errors) > 0:
        return errors

    errors.extend(check_acceptance(plan))
    errors.extend(check_final_task(plan))
    return errors


# ---------------------------------------------------------------- structure


def check_duplicate_ids(plan: Plan) -> list[str]:
    errors = []
    seen = set()
    for task in plan.tasks:
        if task.id in seen:
            errors.append(f"duplicate task id: {task.id!r}")
        seen.add(task.id)
    return errors


def check_deps_exist(plan: Plan) -> list[str]:
    errors = []
    ids = task_ids(plan)
    for task in plan.tasks:
        for dep in task.deps:
            if dep == task.id:
                errors.append(f"task {task.id!r} depends on itself")
            elif dep not in ids:
                errors.append(f"task {task.id!r} has unknown dep {dep!r}")
    return errors


def check_tools(plan: Plan) -> list[str]:
    errors = []
    for task in plan.tasks:
        for tool in task.subagent.tools:
            if tool not in KNOWN_TOOLS:
                errors.append(
                    f"task {task.id!r} uses unknown tool {tool!r} (known: {', '.join(KNOWN_TOOLS)})"
                )
    return errors


def check_file_paths(plan: Plan) -> list[str]:
    errors = []
    for task in plan.tasks:
        for path in task.files:
            reason = unsafe_reason(path)
            if reason is not None:
                errors.append(f"task {task.id!r} has unsafe file path {path!r}: {reason}")
    return errors


def check_write_permissions(plan: Plan) -> list[str]:
    errors = []
    for task in plan.tasks:
        has_write = "write_file" in task.subagent.tools
        if has_write and len(task.files) == 0:
            errors.append(f"task {task.id!r} has write_file but declares no files")
        if not has_write and len(task.files) > 0:
            errors.append(f"task {task.id!r} declares files but lacks the write_file tool")
    return errors


# ---------------------------------------------------------------- graph


def check_cycles(plan: Plan) -> list[str]:
    """Kahn's algorithm: whatever cannot be ordered is part of a cycle."""
    order = topological_order(plan)
    if len(order) == len(plan.tasks):
        return []
    ordered = set(order)
    stuck = []
    for task in plan.tasks:
        if task.id not in ordered:
            stuck.append(task.id)
    return [f"dependency cycle among tasks: {', '.join(sorted(stuck))}"]


def topological_order(plan: Plan) -> list[str]:
    """Return task ids in dependency order (ties broken by plan order).

    Tasks that sit in a cycle are left out.
    """
    remaining_deps = {}
    for task in plan.tasks:
        remaining_deps[task.id] = set(task.deps)

    order = []
    progress = True
    while progress:
        progress = False
        for task in plan.tasks:
            if task.id in order:
                continue
            if len(remaining_deps[task.id]) == 0:
                order.append(task.id)
                remove_from_all(remaining_deps, task.id)
                progress = True
    return order


def remove_from_all(remaining_deps: dict[str, set[str]], task_id: str) -> None:
    for deps in remaining_deps.values():
        deps.discard(task_id)


def ancestors(plan: Plan, task_id: str) -> set[str]:
    """All tasks that `task_id` depends on, directly or indirectly."""
    by_id = tasks_by_id(plan)
    found = set()
    to_visit = list(by_id[task_id].deps)
    while len(to_visit) > 0:
        current = to_visit.pop()
        if current in found:
            continue
        found.add(current)
        to_visit.extend(by_id[current].deps)
    return found


def dependents(plan: Plan, task_id: str) -> set[str]:
    """All tasks that depend on `task_id`, directly or indirectly."""
    found = set()
    for task in plan.tasks:
        if task_id in ancestors(plan, task.id):
            found.add(task.id)
    return found


# ---------------------------------------------------------------- checks and final task


def check_acceptance(plan: Plan) -> list[str]:
    errors = []
    for task in plan.tasks:
        errors.extend(check_one_acceptance(plan, task))
    return errors


def check_one_acceptance(plan: Plan, task: Task) -> list[str]:
    check = task.acceptance_check
    writes_code = any_python_file(task.files)

    if check.kind == "review":
        if writes_code:
            return [f"task {task.id!r} writes Python files, so its acceptance_check must be kind 'tests'"]
        if not check.criteria:
            return [f"task {task.id!r} has a review check without criteria"]
        return []

    if not check.command:
        return [f"task {task.id!r} has a tests check without a command"]
    try:
        _argv, paths = parse_allowed_command(check.command)
    except CommandNotAllowed as error:
        return [f"task {task.id!r}: {error}"]

    visible_files = files_visible_to(plan, task)
    errors = []
    for path in paths:
        if not path_is_covered(path, visible_files):
            errors.append(
                f"task {task.id!r} test path {path!r} is not among its own files or its dependencies' files"
            )
    return errors


def files_visible_to(plan: Plan, task: Task) -> list[str]:
    by_id = tasks_by_id(plan)
    files = list(task.files)
    for ancestor_id in ancestors(plan, task.id):
        files.extend(by_id[ancestor_id].files)
    return files


def path_is_covered(path: str, files: list[str]) -> bool:
    """A test path is fine if it is one of the files or a folder containing one."""
    for file in files:
        if is_inside(file, path):
            return True
    return False


def any_python_file(files: list[str]) -> bool:
    for path in files:
        if normalize(path).endswith(".py"):
            return True
    return False


def check_final_task(plan: Plan) -> list[str]:
    sinks = find_sinks(plan)
    if len(sinks) != 1:
        return [
            "the plan must end with exactly one final merge/e2e task that depends (directly or "
            f"indirectly) on all others; tasks with no dependents: {', '.join(sinks)}"
        ]
    final_id = sinks[0]
    errors = []
    expected = task_ids(plan) - {final_id}
    missing = expected - ancestors(plan, final_id)
    if len(missing) > 0:
        errors.append(f"final task {final_id!r} does not depend on: {', '.join(sorted(missing))}")
    final_task = tasks_by_id(plan)[final_id]
    if final_task.acceptance_check.kind != "tests":
        errors.append(f"final task {final_id!r} must have a 'tests' acceptance_check (end-to-end tests)")
    return errors


def find_sinks(plan: Plan) -> list[str]:
    has_dependents = set()
    for task in plan.tasks:
        for dep in task.deps:
            has_dependents.add(dep)
    sinks = []
    for task in plan.tasks:
        if task.id not in has_dependents:
            sinks.append(task.id)
    return sinks


def final_task_id(plan: Plan) -> str:
    return find_sinks(plan)[0]


# ---------------------------------------------------------------- small helpers


def task_ids(plan: Plan) -> set[str]:
    ids = set()
    for task in plan.tasks:
        ids.add(task.id)
    return ids


def tasks_by_id(plan: Plan) -> dict[str, Task]:
    result = {}
    for task in plan.tasks:
        result[task.id] = task
    return result
