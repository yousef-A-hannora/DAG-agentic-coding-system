"""Plan validation: duplicates, unknown deps and tools, cycles, paths, checks, final task."""

from dag_agent.models import AcceptanceCheck, Plan
from dag_agent.validation import topological_order, validate_plan
from tests.helpers import make_final_task, make_task


def test_valid_plan_has_no_errors():
    plan = Plan(tasks=[make_task("a"), make_task("b", deps=["a"]), make_final_task(["b"])])
    assert validate_plan(plan) == []


def test_duplicate_ids_are_rejected():
    plan = Plan(tasks=[make_task("a"), make_task("a"), make_final_task(["a"])])
    assert "duplicate task id: 'a'" in validate_plan(plan)


def test_unknown_dep_is_rejected():
    plan = Plan(tasks=[make_task("a", deps=["ghost"]), make_final_task(["a"])])
    assert "task 'a' has unknown dep 'ghost'" in validate_plan(plan)


def test_self_dependency_is_rejected():
    plan = Plan(tasks=[make_task("a", deps=["a"]), make_final_task(["a"])])
    assert "task 'a' depends on itself" in validate_plan(plan)


def test_unknown_tool_is_rejected():
    task = make_task("a")
    task.subagent.tools.append("shell")
    plan = Plan(tasks=[task, make_final_task(["a"])])
    errors = validate_plan(plan)
    assert len(errors) == 1
    assert "unknown tool 'shell'" in errors[0]


def test_cycle_is_detected():
    plan = Plan(tasks=[
        make_task("a", deps=["c"]),
        make_task("b", deps=["a"]),
        make_task("c", deps=["b"]),
        make_final_task(["c"]),
    ])
    assert validate_plan(plan) == ["dependency cycle among tasks: a, b, c, final"]


def test_path_traversal_in_files_is_rejected():
    plan = Plan(tasks=[make_task("a", files=["../evil.py"]), make_final_task(["a"])])
    errors = validate_plan(plan)
    assert "task 'a' has unsafe file path '../evil.py': contains '..'" in errors


def test_absolute_path_in_files_is_rejected():
    plan = Plan(tasks=[make_task("a", files=["C:/Windows/x.txt"]), make_final_task(["a"])])
    assert "task 'a' has unsafe file path 'C:/Windows/x.txt': drive letter" in validate_plan(plan)


def test_plan_needs_exactly_one_final_task():
    plan = Plan(tasks=[make_task("a"), make_task("b"), make_final_task(["a"])])
    errors = validate_plan(plan)
    assert len(errors) == 1
    assert "exactly one final" in errors[0]
    assert "b" in errors[0]


def test_final_task_must_run_tests():
    final = make_final_task(["a"])
    final.files = ["REPORT.md"]
    final.acceptance_check = AcceptanceCheck(kind="review", criteria="looks fine")
    plan = Plan(tasks=[make_task("a"), final])
    assert "final task 'final' must have a 'tests' acceptance_check (end-to-end tests)" in validate_plan(plan)


def test_python_task_must_use_tests_check():
    plan = Plan(tasks=[make_task("a", files=["app.py"]), make_final_task(["a"])])
    assert "task 'a' writes Python files, so its acceptance_check must be kind 'tests'" in validate_plan(plan)


def test_test_command_must_be_allowlisted():
    final = make_final_task(["a"])
    final.acceptance_check.command = "bash -c 'rm -rf /'"
    plan = Plan(tasks=[make_task("a"), final])
    errors = validate_plan(plan)
    assert len(errors) == 1
    assert "command not allowlisted" in errors[0]


def test_test_path_must_belong_to_task_or_ancestors():
    final = make_final_task(["a"])
    final.acceptance_check.command = "pytest -q tests/test_other.py"
    plan = Plan(tasks=[make_task("a"), final])
    assert (
        "task 'final' test path 'tests/test_other.py' is not among its own files or its dependencies' files"
        in validate_plan(plan)
    )


def test_test_folder_covering_task_files_is_allowed():
    final = make_final_task(["a"])
    final.acceptance_check.command = "python -m pytest -q tests"
    plan = Plan(tasks=[make_task("a"), final])
    assert validate_plan(plan) == []


def test_write_file_requires_declared_files():
    task = make_task("a", files=[])
    plan = Plan(tasks=[task, make_final_task(["a"])])
    assert "task 'a' has write_file but declares no files" in validate_plan(plan)


def test_topological_order_follows_deps_then_plan_order():
    plan = Plan(tasks=[
        make_task("c", deps=["a", "b"]),
        make_task("a"),
        make_task("b"),
        make_final_task(["c"]),
    ])
    assert topological_order(plan) == ["a", "b", "c", "final"]
