"""Run allowlisted test commands inside a Docker container.

No shell is used. The container has no network, limited memory/CPU/processes,
and receives no environment variables, so API keys can never reach it.
"""

import asyncio
import os
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path

from dag_agent.paths import unsafe_reason

RUNNER_IMAGE = "dag-agent-runner"
ALLOWED_FLAGS = ("-q", "-x", "-v", "--tb=short", "--tb=line", "--tb=no")
MAX_OUTPUT_CHARS = 8000


class CommandNotAllowed(ValueError):
    pass


@dataclass
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool = False


def parse_allowed_command(command: str) -> tuple[list[str], list[str]]:
    """Check a command against the allowlist.

    Returns (argv, path_arguments). Raises CommandNotAllowed otherwise.
    Allowed: `pytest [flags] [paths]` or `python -m pytest [flags] [paths]`.
    """
    try:
        argv = shlex.split(command)
    except ValueError as error:
        raise CommandNotAllowed(f"cannot parse command: {error}")

    if argv[:1] == ["pytest"]:
        rest = argv[1:]
    elif argv[:3] == ["python", "-m", "pytest"]:
        rest = argv[3:]
    else:
        raise CommandNotAllowed(
            f"command not allowlisted: {command!r} (use 'pytest ...' or 'python -m pytest ...')"
        )

    paths = []
    for argument in rest:
        if argument.startswith("-"):
            if argument not in ALLOWED_FLAGS:
                raise CommandNotAllowed(f"flag not allowed: {argument} (allowed: {', '.join(ALLOWED_FLAGS)})")
            continue
        reason = unsafe_reason(argument)
        if reason is not None:
            raise CommandNotAllowed(f"unsafe path {argument!r}: {reason}")
        paths.append(argument)
    return argv, paths


def docker_available() -> bool:
    return shutil.which("docker") is not None


def build_docker_argv(workspace: Path, pytest_argv: list[str], container_name: str) -> list[str]:
    pytest_args = pytest_argv[1:] if pytest_argv[0] == "pytest" else pytest_argv[3:]
    return [
        "docker", "run", "--rm",
        "--name", container_name,
        "--network", "none",
        "--memory", "512m",
        "--cpus", "1",
        "--pids-limit", "128",
        "-v", f"{workspace.resolve()}:/work",
        "-w", "/work",
        RUNNER_IMAGE,
        "python", "-m", "pytest", "-p", "no:cacheprovider", *pytest_args,
    ]


async def run_in_sandbox(workspace: Path, command: str, timeout_seconds: int, container_name: str) -> CommandResult:
    """Run an allowlisted command in Docker. Never falls back to the host."""
    argv, _paths = parse_allowed_command(command)
    if not docker_available():
        return CommandResult(exit_code=-1, output="Docker is not available; tests cannot run.")

    docker_argv = build_docker_argv(workspace, argv, container_name)
    process = await asyncio.create_subprocess_exec(
        *docker_argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=minimal_host_env(),
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        await kill_container(container_name)
        process.kill()
        await process.wait()
        return CommandResult(exit_code=-1, output=f"Timed out after {timeout_seconds}s", timed_out=True)

    text = stdout.decode("utf-8", errors="replace")
    return CommandResult(exit_code=process.returncode, output=truncate(text))


def minimal_host_env() -> dict[str, str]:
    """Environment for the docker CLI itself: only what it needs, no API keys."""
    keep = ("PATH", "SYSTEMROOT", "USERPROFILE", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA")
    env = {}
    for name in keep:
        if name in os.environ:
            env[name] = os.environ[name]
    return env


async def kill_container(container_name: str) -> None:
    process = await asyncio.create_subprocess_exec(
        "docker", "kill", container_name,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await process.wait()


def truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return text[:half] + "\n... [output truncated] ...\n" + text[-half:]


async def ensure_runner_image(dockerfile: Path) -> str | None:
    """Build the sandbox image if it is missing. Returns an error message or None."""
    if not docker_available():
        return "Docker CLI not found. Install Docker Desktop: run_tests needs it."
    inspect = await asyncio.create_subprocess_exec(
        "docker", "image", "inspect", RUNNER_IMAGE,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    if await inspect.wait() == 0:
        return None
    build = await asyncio.create_subprocess_exec(
        "docker", "build", "-t", RUNNER_IMAGE, "-f", str(dockerfile), str(dockerfile.parent),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    output, _ = await build.communicate()
    if build.returncode != 0:
        return "docker build failed:\n" + truncate(output.decode("utf-8", errors="replace"))
    return None
