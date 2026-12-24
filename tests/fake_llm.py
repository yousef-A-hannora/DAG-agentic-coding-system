"""A scripted LLM for tests. No API key, no network.

It has the same `complete(model, system, messages, tools)` signature as the
real LLM client. It finds the task id in the system prompt ("TASK_ID: <id>"),
looks up what that task should do on this attempt, and replies with
`write_file` tool calls followed by a short "done" message.
"""

import asyncio
import re
from dataclasses import dataclass, field

from dag_agent.models import LLMResponse, ToolCall, TokenUsage

TASK_ID_PATTERN = re.compile(r"TASK_ID: (\S+)")


@dataclass
class Behaviour:
    """What a task does on one attempt."""

    content: str = "ok"        # written to every declared file; "FAIL" makes the fake checker fail
    delay: float = 0.05        # seconds spent "thinking" before the tool calls
    crash: bool = False        # raise an exception instead of answering


@dataclass
class CallRecord:
    task_id: str
    model: str
    attempt: int
    system: str
    first_user_message: str


@dataclass
class FakeLLM:
    files_by_task: dict[str, list[str]]
    script: dict[str, list[Behaviour]] = field(default_factory=dict)
    calls: list[CallRecord] = field(default_factory=list)
    attempts_seen: dict[str, int] = field(default_factory=dict)
    active: int = 0
    peak_active: int = 0

    async def complete(self, model: str, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        task_id = find_task_id(system)
        if is_first_turn(messages):
            return await self.first_turn(task_id, model, system, messages, tools)
        return LLMResponse(text=f"{task_id} done", usage=TokenUsage(input_tokens=20, output_tokens=5))

    async def first_turn(self, task_id, model, system, messages, tools) -> LLMResponse:
        attempt = self.attempts_seen.get(task_id, 0) + 1
        self.attempts_seen[task_id] = attempt
        self.calls.append(CallRecord(task_id, model, attempt, system, messages[0]["content"]))
        behaviour = self.behaviour_for(task_id, attempt)

        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(behaviour.delay)
        finally:
            self.active -= 1

        if behaviour.crash:
            raise RuntimeError(f"fake LLM crash for {task_id}")
        return LLMResponse(
            text="",
            tool_calls=self.write_calls(task_id, behaviour.content),
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        )

    def behaviour_for(self, task_id: str, attempt: int) -> Behaviour:
        behaviours = self.script.get(task_id, [])
        if attempt <= len(behaviours):
            return behaviours[attempt - 1]
        if len(behaviours) > 0:
            return behaviours[-1]
        return Behaviour()

    def write_calls(self, task_id: str, content: str) -> list[ToolCall]:
        calls = []
        for index, path in enumerate(self.files_by_task.get(task_id, [])):
            calls.append(
                ToolCall(
                    id=f"{task_id}-{index}",
                    name="write_file",
                    arguments={"path": path, "content": f"{content} from {task_id}\n"},
                )
            )
        return calls

    def calls_for(self, task_id: str) -> list[CallRecord]:
        matching = []
        for call in self.calls:
            if call.task_id == task_id:
                matching.append(call)
        return matching


def find_task_id(system: str) -> str:
    match = TASK_ID_PATTERN.search(system)
    if match is None:
        raise AssertionError("fake LLM: no TASK_ID in system prompt")
    return match.group(1)


def is_first_turn(messages: list[dict]) -> bool:
    for message in messages:
        if message["role"] == "tool":
            return False
    return True
