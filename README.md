# DAG Coding Agent

**Team names:**
1. Yousef Ahmed Hannora
2. Marly medhat
3. Shehab ahmed
## About the project

You describe a program in one sentence, and a team of AI subagents builds it.

1. **Plan:** a planner model splits the request into small tasks and links them in a graph
   (a DAG), so each task knows which tasks must finish first.
2. **Choose models:** every task gets a difficulty score from 1 to 10. Easy tasks go to a fast
   model, and harder ones to a stronger model.
3. **Run:** the scheduler starts each task when its dependencies have passed, and runs
   independent tasks at the same time (3 workers by default).
4. **Check:** a task passes only after a real check: tests in a Docker sandbox, or a review by
   a separate model call. The worker's own "done" is never trusted.
5. **Recover:** a failed task is retried with its error, then moved to a stronger model, and
   finally the planner can repair the plan once.

Every step is recorded in a trace file. The scheduler is written from scratch with `asyncio`,
without an agent framework. See [DESIGN.md](DESIGN.md) for the architecture.

## Screenshots from a successful run

Request: *"Make a website with a UI, login/sign up, and an info page"*

Run `run_20261224_013808` used free OpenRouter models. All 5 tasks passed on the first attempt,
in about 10 minutes including planning.

**Task graph:** the tasks, their dependencies, and the model level used for each.

![Task graph with five passed tasks](docs/screenshots/1-graph.png)

**Timeline:** `db_layer` and `ui_templates` ran in parallel; the others waited for their dependencies.

![Timeline of the five tasks](docs/screenshots/2-timeline.png)

**Summary:** result, tokens per model, and execution order.

![Run summary](docs/screenshots/3-summary.png)

### The website it built

![Sign-up page of the generated website](docs/screenshots/4-site-signup.png)

![Info page of the generated website](docs/screenshots/5-site-info.png)

Sign-up, login and the info page worked, but most of the CSS had no effect: it styled classes
such as `.nav` that the HTML never used. The menu also kept showing Login after logging in.

### Latest run, after the CSS fix

We added an automatic check that fails a task when its CSS classes are not used by its HTML
([css_check.py](dag_agent/css_check.py)), and clearer planner rules for state shared between tasks.
The next run (`run_20261224_091806`) produced a styled site with a menu that follows the login state:

![Styled sign-up page](docs/screenshots/6-css-fix-signup.png)

![Home page after signing up, with a Logout link](docs/screenshots/7-css-fix-logged-in.png)

**This run did not finish successfully:** 4 of 5 tasks passed. The last one, `integration`, wrote
end-to-end tests with 3 wrong URLs (`/auth/signup` instead of `/signup`), and the free daily limit
of OpenRouter ran out before it could correct them. The agent reported the run as failed.

## Setup

Requirements: Python 3.11+, Docker (running), an API key.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then set LLM_API_KEY in .env
docker build -t dag-agent-runner -f docker/Dockerfile.runner docker
```

The sandbox image is also built automatically on the first real run.

`.env` settings:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `openai` or `openrouter` |
| `LLM_API_KEY` | — | API key for that provider |
| `MODEL_FAST` / `MODEL_MEDIUM` / `MODEL_STRONG` | Haiku / Sonnet / Opus 5.5 | used for scores 1-4 / 5-7 / 8-10 |
| `MODEL_FALLBACKS` | — | OpenRouter only: comma-separated models to try when one is overloaded (first 2 used) |
| `MAX_WORKERS` | 3 | tasks running at once |
| `MAX_TOOL_CALLS` | 25 | tool calls per worker attempt |
| `TEST_TIMEOUT_SECONDS` | 120 | per sandbox test run |

### Free models with OpenRouter

Create a key at https://openrouter.ai/keys and set this in `.env`:

```
LLM_PROVIDER=openrouter
LLM_API_KEY=your-key
MODEL_FAST=nvidia/nemotron-3.5-lightning:free
MODEL_MEDIUM=nvidia/nemotron-3.5-super-vl:free
MODEL_STRONG=z-ai/glm-5.3:free
MODEL_FALLBACKS=nvidia/nemotron-3.5-super-vl:free,recursive/flint-v1.1:free
```

Models must support tool calls. Free model names change over time; see
https://openrouter.ai/models. Free models are limited per minute and per day
(https://openrouter.ai/docs/api-reference/limits), so a large run can stop partway.

## Usage

```powershell
.venv\Scripts\python main.py "Make a website with a UI, login/sign up, and an info page"
.venv\Scripts\python main.py --plan-only "Make a website with a UI, login/sign up, and an info page"
```

Options: `--plan-only` (print the DAG, don't run it), `--max-workers N`, `--run-id NAME`.

### Web interface

```powershell
.venv\Scripts\python main.py --ui
```

Then open http://127.0.0.1:8765. From there you can:
- start a run (request, plan-only, number of workers); one run at a time
- watch the DAG live: tasks by level, colored by status, with the model tier and attempt count
- click a task for its spec, subagent prompt and tools, every attempt, and the error/check output
- see a timeline of attempts (parallel work and retries), the run summary, the generated files,
  and the raw trace events
- reopen any past run from the list (it replays that run's `trace.jsonl`)

The server uses only the Python standard library, listens on 127.0.0.1 only, rejects other
`Host` headers, and only starts runs from JSON requests. It re-reads `.env` on every request,
so adding the key does not need a restart.

Output:
- generated code: `workspace/<run_id>/`
- trace: `runs/<run_id>/trace.jsonl` (also copied to `workspace/<run_id>.trace.jsonl`)
- a summary at the end: execution order, attempts/retries, tokens per model, total time,
  and failed/blocked tasks with their last error. Exit code 0 only if every task passed.

The trace is kept outside the generated project, so workers and the sandbox cannot read it.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The scheduler tests use a fake LLM (`tests/fake_llm.py`) and need no API key.
`tests/test_web.py` starts the web server on a free port against a run made with the
fake LLM (`tests/fake_run.py`; its trace is marked `"fake_llm": true`).
The sandbox tests in `tests/test_checker.py` run real containers when the
`dag-agent-runner` image exists and are skipped otherwise.

## Layout

```
main.py                 CLI (and --ui)
dag_agent/app.py        one run: plan, execute, report (shared by CLI and UI)
dag_agent/web.py        local web server: run API, live trace stream (SSE), files
dag_agent/ui/           the single-page interface (HTML, CSS, plain JS)
dag_agent/planner.py    plan + replan + repair prompts
dag_agent/validation.py plan validation (ids, deps, tools, cycles, paths, checks, final task)
dag_agent/scheduler.py  ready queue, worker pool, file locks, retry/escalate/repair
dag_agent/worker.py     subagent tool loop
dag_agent/tools.py      read_file / write_file / list_files / run_tests (jailed)
dag_agent/sandbox.py    allowlisted pytest in Docker (no network, no env)
dag_agent/checker.py    pass/fail: tests or independent review
dag_agent/css_check.py  finds CSS classes the HTML never uses
dag_agent/llm_client.py Anthropic / OpenAI / OpenRouter wrapper
dag_agent/trace.py      trace.jsonl with secret redaction
dag_agent/report.py     DAG printout and run summary
```
