"""Pydantic models shared by the planner, scheduler, worker and checker."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

KNOWN_TOOLS = ("read_file", "write_file", "list_files", "run_tests")


# ---------------------------------------------------------------- plan (from the planner LLM)


class SubagentSpec(BaseModel):
    name: str
    system_prompt: str
    tools: list[str]


class AcceptanceCheck(BaseModel):
    kind: Literal["tests", "review"]
    command: str | None = None
    criteria: str | None = None


class Task(BaseModel):
    id: str
    title: str
    description: str
    deps: list[str] = Field(default_factory=list)
    score: int = Field(ge=1, le=10)
    files: list[str] = Field(default_factory=list)
    acceptance_check: AcceptanceCheck
    subagent: SubagentSpec


class Plan(BaseModel):
    summary: str = ""
    tasks: list[Task]


# ---------------------------------------------------------------- runtime


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"


class ModelTier(str, Enum):
    FAST = "fast"
    MEDIUM = "medium"
    STRONG = "strong"


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


def add_usage(totals: dict[str, TokenUsage], model: str, usage: TokenUsage) -> None:
    """Add usage to the running total of one model."""
    if model not in totals:
        totals[model] = TokenUsage()
    totals[model].add(usage)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class LLMResponse(BaseModel):
    """Provider-neutral reply from the LLM client (or the fake LLM in tests)."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""  # model that really answered; can be a fallback, not the requested one
    raw: list | None = None  # provider content blocks, echoed back unchanged in the next turn


class DependencySummary(BaseModel):
    task_id: str
    title: str
    files: list[str]
    summary: str


class WorkerContext(BaseModel):
    """Everything a worker gets besides its own task."""

    attempt: int
    dependency_summaries: list[DependencySummary] = Field(default_factory=list)
    previous_error: str | None = None


class AttemptOutcome(BaseModel):
    """What a worker reports. The scheduler never uses it to decide pass/fail."""

    final_message: str = ""
    files_written: list[str] = Field(default_factory=list)
    tool_calls: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    usage_by_model: dict[str, TokenUsage] = Field(default_factory=dict)  # by the model that answered
    error: str | None = None


class CheckResult(BaseModel):
    passed: bool
    output: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""  # model used by a reviewer, if any


class TaskRun(BaseModel):
    """Scheduler-side state of one task."""

    task: Task
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    tier: ModelTier = ModelTier.FAST
    last_error: str | None = None
    result_summary: str = ""
    repaired: bool = False
