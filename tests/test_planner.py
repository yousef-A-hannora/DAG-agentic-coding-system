"""Planner tests with a scripted LLM: parsing, replanning and giving up."""

import asyncio

import pytest

from dag_agent.models import LLMResponse, Plan, TokenUsage
from dag_agent.planner import Planner, PlanningError
from dag_agent.trace import Trace
from tests.helpers import make_final_task, make_task


class ScriptedLLM:
    """Returns the given replies in order and records the messages it saw."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.seen_messages: list[list[dict]] = []

    async def complete(self, model, system, messages, tools):
        self.seen_messages.append(list(messages))
        return LLMResponse(text=self.replies.pop(0), usage=TokenUsage(input_tokens=10, output_tokens=5))


def good_plan_json() -> str:
    plan = Plan(summary="s", tasks=[make_task("a"), make_final_task(["a"])])
    return plan.model_dump_json()


def cyclic_plan_json() -> str:
    plan = Plan(summary="s", tasks=[make_task("a", deps=["final"]), make_final_task(["a"])])
    return plan.model_dump_json()


def make_planner(replies, tmp_path):
    llm = ScriptedLLM(replies)
    planner = Planner(llm, "fake-strong", Trace(tmp_path / "trace.jsonl", "t"))
    return planner, llm


def test_valid_plan_is_accepted_first_time(tmp_path):
    planner, llm = make_planner([good_plan_json()], tmp_path)

    plan = asyncio.run(planner.make_plan("build it"))

    assert [task.id for task in plan.tasks] == ["a", "final"]
    assert len(llm.seen_messages) == 1
    assert planner.usage.input_tokens == 10


def test_code_fenced_json_is_accepted(tmp_path):
    planner, llm = make_planner(["Here you go:\n```json\n" + good_plan_json() + "\n```"], tmp_path)

    plan = asyncio.run(planner.make_plan("build it"))

    assert len(plan.tasks) == 2


def test_invalid_plan_is_sent_back_with_errors(tmp_path):
    planner, llm = make_planner([cyclic_plan_json(), good_plan_json()], tmp_path)

    plan = asyncio.run(planner.make_plan("build it"))

    assert len(plan.tasks) == 2
    replan_prompt = llm.seen_messages[1][-1]["content"]
    assert "rejected by the validator" in replan_prompt
    assert "dependency cycle" in replan_prompt
    assert len(planner.trace.events_of("plan_rejected")) == 1


def test_gives_up_after_two_replans(tmp_path):
    planner, llm = make_planner(["not json", cyclic_plan_json(), cyclic_plan_json(), good_plan_json()], tmp_path)

    with pytest.raises(PlanningError) as raised:
        asyncio.run(planner.make_plan("build it"))

    assert len(llm.seen_messages) == 3  # 1 plan + 2 replans
    assert "dependency cycle" in raised.value.errors[0]
