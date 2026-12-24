"""DAG coding agent.

Usage:
  python main.py "Make a website with a UI, login/sign up, and an info page"
  python main.py --plan-only "..."
  python main.py --ui            (web interface on http://127.0.0.1:8765)
"""

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

from dag_agent.app import new_run_id, run_agent, run_paths
from dag_agent.config import load_settings

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A coding agent that plans and runs its own DAG of subagents.")
    parser.add_argument("request", nargs="?", help="what to build")
    parser.add_argument("--plan-only", action="store_true", help="print the DAG and exit without running it")
    parser.add_argument("--max-workers", type=int, default=None, help="override MAX_WORKERS from .env")
    parser.add_argument("--run-id", default=None, help="name of the run (default: timestamp)")
    parser.add_argument("--ui", action="store_true", help="start the web interface instead")
    parser.add_argument("--port", type=int, default=8765, help="port for --ui")
    args = parser.parse_args(argv)
    if not args.ui and not args.request:
        parser.error("a request is required (or use --ui)")
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.ui:
        from dag_agent.web import serve

        serve(PROJECT_ROOT, port=args.port)
        return 0

    settings = load_settings(PROJECT_ROOT / ".env")
    if args.max_workers is not None:
        settings.max_workers = args.max_workers
    run_id = args.run_id or new_run_id()
    exit_code = asyncio.run(run_agent(args.request, settings, PROJECT_ROOT, run_id, plan_only=args.plan_only))

    workspace, trace_path = run_paths(PROJECT_ROOT, settings, run_id)
    if trace_path.exists() and not args.plan_only:
        shutil.copy(trace_path, workspace.parent / f"{run_id}.trace.jsonl")
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
