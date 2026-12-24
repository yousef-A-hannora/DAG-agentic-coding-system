# DAG Coding Agent — Design

A coding agent that designs its own team at runtime. Given a coding request it
plans a DAG of tasks, writes a subagent spec for each task, runs the tasks in
dependency order with a bounded worker pool, verifies every task with a real
check, and delivers working code in `workspace/<run_id>/`.

No agent framework: the planner, scheduler, worker loop and checks are plain
Python + asyncio so the control flow is readable end to end.

---

## 1. Architecture

```mermaid
flowchart TD
    U["main.py &quot;request&quot;"] --> P["Planner (LLM, strong model)"]
    P -->|JSON| V{"Validation (code)<br/>ids · deps · tools · cycles ·<br/>files · checks · final task"}
    V -->|errors, max 2 replans| P
    V -->|valid Plan| PO{"--plan-only?"}
    PO -->|yes| PR["Print DAG and exit"]
    PO -->|no| S["Scheduler (code)<br/>ready queue · MAX_WORKERS ·<br/>file-conflict guard"]
    S -->|task + model by score| W["Worker (LLM + allowed tools)"]
    W --> T["Tools<br/>read_file · write_file ·<br/>list_files · run_tests"]
    T --> WS[("workspace/&lt;run_id&gt;/")]
    T --> D["Docker sandbox<br/>no network · timeout"]
    W -->|attempt finished| C{"Checker (code)<br/>run acceptance check"}
    C -->|pass| S
    C -->|fail| R["Recovery ladder<br/>1: same model + error<br/>2: stronger model<br/>3: planner repair (once/run)"]
    R --> S
    R -->|repair| P
    S --> FIN["Final merge + e2e task"]
    FIN --> REP["Summary report"]
    P -.-> TR[("trace.jsonl")]
    W -.-> TR
    C -.-> TR
    S -.-> TR
```

### Task lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> READY: all deps PASSED
    PENDING --> BLOCKED: a dep FAILED/BLOCKED
    READY --> RUNNING: worker slot free and no file overlap
    RUNNING --> PASSED: check passes
    RUNNING --> READY: check fails, retries left
    RUNNING --> REPAIRING: 3rd failure, repair unused
    REPAIRING --> PENDING: replaced by repaired subtree
    RUNNING --> FAILED: 3rd failure, repair used or repair invalid
    PASSED --> [*]
    FAILED --> [*]
    BLOCKED --> [*]
```

---

## 2. Project layout

```
main.py                    CLI: request, --plan-only, --max-workers, --run-id
.env.example               provider, key, model names, limits
docker/Dockerfile.runner   sandbox image (python, pytest, flask)
dag_agent/
  config.py                load .env into a Settings object (Pydantic)
  models.py                Pydantic models: Plan, Task, SubagentSpec, AcceptanceCheck, ...
  llm_client.py            one small wrapper: complete(model, system, messages, tools)
  planner.py               plan prompt, parse, replan loop, repair
  validation.py            pure functions: plan -> list of error strings
  model_choice.py          score -> fast / medium / strong, plus escalation
  scheduler.py             ready queue, worker pool, file locks, recovery ladder
  worker.py                builds an agent from a SubagentSpec and runs the tool loop
  tools.py                 the four tools, path jail, write allowlist
  sandbox.py               docker run wrapper for allowlisted commands
  checker.py               decides pass/fail: run tests or LLM review
  trace.py                 append-only trace.jsonl writer with secret redaction
  report.py                end-of-run summary
tests/
  fake_llm.py              scripted LLM, no API key
  fake_checker.py          check runner that needs no Docker
  test_scheduler.py        order, parallelism, limit, conflicts, retry, escalation, blocked
  test_validation.py       duplicates, unknown deps/tools, cycles, final task
  test_tools.py            path traversal, write allowlist, command allowlist
```

Planner, scheduler, worker, tools, LLM client and trace are in separate files,
as requested.

---

## 3. Data model (Pydantic)

```python
class SubagentSpec(BaseModel):
    name: str
    system_prompt: str
    tools: list[str]            # subset of the 4 known tools

class AcceptanceCheck(BaseModel):
    kind: Literal["tests", "review"]
    command: str | None = None  # kind == "tests": e.g. "pytest -q tests/test_auth.py"
    criteria: str | None = None # kind == "review": what the reviewer must confirm

class Task(BaseModel):
    id: str                     # short slug, e.g. "auth_backend"
    title: str
    description: str
    deps: list[str]
    score: int = Field(ge=1, le=10)
    files: list[str]            # relative paths this task may write
    acceptance_check: AcceptanceCheck
    subagent: SubagentSpec

class Plan(BaseModel):
    summary: str
    tasks: list[Task]
```

Runtime state (`TaskRun`: status, attempts, current model, last error, result
summary) lives in the scheduler, not in the plan, so the plan stays the pure
output of the planner.

---

## 4. Flow in detail

### 4.1 Planner
- Uses the **strong** model. The system prompt describes: the JSON schema, the
  four tools, the sandbox stack (Python 3.12, Flask, pytest; no network), and
  the rules below. It asks for JSON only.
- The reply is parsed with `Plan.model_validate_json` (after stripping a code
  fence if present). Pydantic errors count as validation errors.

### 4.2 Validation (code, `validation.py`)
Returns a list of human-readable errors; empty means valid. Checks:
1. Duplicate task ids.
2. Deps that name unknown ids, or a task depending on itself.
3. Tools not in `{read_file, write_file, list_files, run_tests}`.
4. Cycles (Kahn's algorithm; the error names the tasks left in the cycle).
5. File paths: relative, no `..`, no absolute paths, no drive letters.
6. Acceptance checks: `tests` needs an allowlisted command whose test files are
   in the task's own `files` or in a dependency's `files`; `review` needs
   `criteria`. A task that writes `.py` files must use `tests`.
7. Final task: there is exactly one sink (task with no dependents), and every
   other task is an ancestor of it. Its check must be `tests`.
8. A task that lists `write_file` must declare at least one file.

On errors, the planner gets its previous JSON plus the error list and is asked
to fix it. At most **2 replans** (3 planner calls total). Still invalid → exit
with the errors printed and traced.

### 4.3 Model choice (code, `model_choice.py`)
`1-4 → fast`, `5-7 → medium`, `8-10 → strong`. `next_stronger(model)` returns
the next tier, or `None` when already on strong.

### 4.4 Scheduler (code, `scheduler.py`)
One asyncio loop, no threads:

```
while there are unfinished tasks:
    mark PENDING tasks READY when all deps are PASSED
    mark PENDING tasks BLOCKED when any dep is FAILED or BLOCKED
    for task in READY (sorted by topological order, then id):
        if running_count == MAX_WORKERS: break
        if task.files overlaps the files of any RUNNING task: skip for now
        start asyncio task: run_attempt(task)
    if nothing is running and nothing could start: stop (deadlock guard)
    wait for FIRST_COMPLETED
    handle result -> PASSED, or apply the recovery ladder
```

- `MAX_WORKERS` defaults to 3 (`.env` or `--max-workers`).
- File overlap uses normalized paths; two tasks sharing any path never run at
  the same time. (They still may both run in sequence if the DAG allows it.)
- The scheduler depends on two small interfaces, `run_worker(task, model)` and
  `check(task)`, injected at construction. Production wires in the real
  worker and checker; tests wire in the fake LLM and a fake checker.

### 4.5 Worker (LLM + tools, `worker.py`)
- Builds an agent from the spec: `system_prompt` from the spec, plus a fixed
  footer with the task description, declared files and acceptance check.
- Only the tools in `spec.tools` are sent to the LLM. A tool call to a tool
  not in the list is refused by the worker even if the model invents it.
- Context from deps: for each dependency, a short summary — title, files
  written, and the first ~600 chars of its final message. Not the full
  transcript. The worker can `read_file` dependency files if it has the tool.
- On retries the previous check output (truncated to ~4k chars) is added.
- Tool-call loop: up to `MAX_TOOL_CALLS` (default 25) per attempt. Hitting the
  limit ends the attempt; the checker still runs, so a worker that did enough
  can still pass.
- The worker's own "done" message is recorded but never used to decide pass.

### 4.6 Testing (code, `checker.py`)
The only judge of pass/fail.
- Always: every declared file that the task must produce exists and is non-empty.
- `tests`: run the command in the Docker sandbox. Pass only if exit code is 0.
  pytest exit code 5 (no tests collected) is a **fail**, so a worker cannot
  pass with an empty test file.
- CSS check (`css_check.py`): if a task writes both CSS and HTML, every class styled in the
  CSS must be used by the HTML. Unused classes fail the attempt before any review.
- `review` (non-code tasks, e.g. docs or HTML copy): a separate reviewer call
  on the **medium** model, not the worker's model, sees the criteria and the
  file contents and must return `{"passed": bool, "reasons": [...]}`
  (Pydantic-validated). Unparseable verdict = fail.

### 4.7 Final task
Enforced by validation (4.2 rule 7): the plan's single sink is a merge + e2e
task that depends, directly or indirectly, on everything else. It typically
writes the app entry point / glue and `tests/test_e2e.py`, and runs the whole
test suite.

---

## 5. Recovery

Per task:

| Attempt | Model | Extra input |
|---|---|---|
| 1 | by score | — |
| 2 | same model | error output of attempt 1 |
| 3 | next stronger tier (stays on strong if already strong) | error output of attempt 2 |

After the 3rd failure:
- **Repair (once per run).** The planner gets the original request, the
  passed tasks (frozen, with summaries), the running tasks (frozen), the failed
  task and its last error, and the not-started tasks. It returns replacement
  tasks for the failed + not-started part only. The merged plan goes through
  full validation (passed/running ids may not change, the final-task rule still
  holds). If valid, the replacement tasks start fresh at attempt 1 but with no
  further repair available. If invalid, the task is marked FAILED.
- **Still failing / repair already used:** the task is FAILED, its transitive
  dependents BLOCKED. Independent tasks keep running. When nothing is left the
  run exits with a non-zero code and a report naming the failed task, its last
  error, and the blocked tasks.

---

## 6. Safety

- **Path jail.** Every path is resolved with `Path.resolve()` against
  `workspace/<run_id>/` and must stay inside it (`is_relative_to`). Rejects
  `..`, absolute paths, drive letters, and symlinks pointing outside.
- **Write allowlist.** `write_file` only accepts paths in the current task's
  `files`. The tool instance is created per attempt with that list bound in.
- **run_tests.** No shell. The command is split with `shlex` and must match an
  allowlist: `pytest ...` or `python -m pytest ...`, with only known flags
  (`-q`, `-x`, `-v`, `--tb=short`) and paths inside the workspace. It runs as
  `docker run --rm --network none --memory 512m --cpus 1 --pids-limit 128
  -v <workspace>:/work -w /work dag-agent-runner <cmd>` with a timeout
  (default 120 s; the container is killed on timeout). No `-e` flags: no
  environment variables, so no API keys, reach the container.
- **Secrets.** Keys are read only by `config.py` and passed only to the LLM SDK.
  `trace.py` redacts any string equal to a configured secret before writing,
  and settings are never dumped into the trace.
- If Docker is not available, `run_tests` fails with a clear error instead of
  falling back to running on the host.

---

## 7. LLM client

`llm_client.py` exposes one async function:

```python
async def complete(model, system, messages, tools) -> LLMResponse
# LLMResponse: text, tool_calls [(id, name, args)], usage (input, output tokens)
```

Provider is chosen by `LLM_PROVIDER` in `.env` (`anthropic`, `openai` or
`openrouter`, which uses the OpenAI format and has free models); the
wrapper translates tool schemas and tool results to that provider's format.
With OpenRouter, `MODEL_FALLBACKS` lists models to try when the requested one is overloaded.
The trace keeps the requested `model` and records who really replied in `answered_by`; token
totals are counted per answering model.
The fake LLM in tests implements the same signature.

`.env.example`:
```
LLM_PROVIDER=anthropic
LLM_API_KEY=
MODEL_FAST=claude-haiku-5-5
MODEL_MEDIUM=claude-sonnet-5-5
MODEL_STRONG=claude-opus-5-5
MAX_WORKERS=3
MAX_TOOL_CALLS=25
TEST_TIMEOUT_SECONDS=120
```

---

## 8. Trace

`runs/<run_id>/trace.jsonl` (kept outside the generated project so workers and the
sandbox cannot read it; copied to `workspace/<run_id>.trace.jsonl` at the end), one JSON
object per line, each with `ts`, `run_id`, `event`:

| event | payload |
|---|---|
| `run_start` | request, settings without secrets |
| `plan` / `plan_rejected` | plan JSON / validation errors, planner attempt no. |
| `subagent_spec` | task id, full spec, chosen model |
| `attempt` | task id, attempt no., model, start, end, result (passed/failed), error, tokens in/out, tool calls used |
| `repair` | failed task, replacement tasks, accepted/rejected |
| `task_state` | task id, new status |
| `run_end` | final statuses, totals |

At the end `report.py` prints: execution order (start order with timestamps),
retries per task, tokens per model, total wall time, and failed/blocked tasks.

---

## 8b. Web interface

`python main.py --ui` serves a local page (stdlib `http.server`, no framework).
The UI does not get a separate data feed: it follows the run's `trace.jsonl` over
Server-Sent Events, so a live run and a past run look the same, and everything the
UI shows is also in the trace. The run itself is the same `app.run_agent` the CLI
uses, started in a background thread (one run at a time). The page is plain
JavaScript and inserts trace content as text only, never as HTML.

## 9. Tests (no API key, no Docker)

`tests/fake_llm.py` scripts replies per task id (e.g. "call write_file, then
say done", "sleep 0.2s", "fail first N times"). It records the model it was
called with and peak concurrency. `fake_checker.py` passes or fails a task by
reading what the fake worker wrote. Covered:

- dependency order (B never starts before A passes)
- parallel execution (independent tasks overlap in time)
- worker limit (peak concurrency never exceeds `MAX_WORKERS`)
- file conflicts (overlapping `files` never run at the same time)
- cycle detection (and duplicates, unknown deps/tools, final-task rule)
- retry (attempt 2 uses the same model and sees the error)
- escalation (attempt 3 uses the next stronger model)
- blocked tasks (dependents BLOCKED, independent tasks still PASSED)
- repair called once per run
- tools: path traversal and writes outside `files` are rejected

---

## 10. Key decisions

1. **Code decides, LLMs propose.** Validation, model choice, scheduling, and
   pass/fail are deterministic code. LLMs only plan, write code and review prose.
2. **Fixed target stack (Python + Flask + pytest) in the sandbox.** The sandbox
   has no network, so it cannot `pip install`; telling the planner exactly what
   is available makes generated tests runnable. The demo website is a Flask app
   with templates, login/sign-up (hashed passwords, SQLite) and an info page.
3. **Tests are part of the task's files.** A code task writes its own tests,
   and the final task adds end-to-end tests. "No tests collected" fails, and
   the final e2e suite catches weak per-task tests.
4. **File-level locking from the plan's `files`**, not from runtime writes, so
   conflicts are known before a task starts.
5. **Dependency injection over mocking.** The scheduler takes `run_worker` and
   `check` callables, which keeps the tests simple and the scheduler small.
6. **Bounded everything:** replans (2), attempts (3), repairs (1/run), tool
   calls (25), test timeout (120 s), workers (3).
7. **Third attempt when already on strong** retries on strong rather than
   skipping, so every task gets the same three attempts before repair.

---

## 11. Build order

1. Models, validation, scheduler + fake LLM tests.
2. Planner (+ `--plan-only`).
3. Tools, sandbox, worker, checker.
4. Recovery (retry, escalation, repair).
5. Real demo run → trace, README.

Tests are run after each step and the real output is shown.

## Open points for your approval
- Provider: Anthropic by default with an OpenAI option in the same wrapper — OK?
- Target stack for generated code: Python/Flask/pytest — OK, or do you want a
  JS stack (would change the sandbox image)?
- No `.env` exists yet; the final demo needs your API key in `.env`.
