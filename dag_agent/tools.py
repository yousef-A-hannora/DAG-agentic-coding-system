"""The four worker tools, jailed to workspace/<run_id>/.

A Toolbox is created per attempt and bound to one task, so `write_file` can
only write that task's declared files and only the tools in the spec exist.
"""

from pathlib import Path

from dag_agent.models import Task
from dag_agent.paths import normalize, unsafe_reason
from dag_agent.sandbox import CommandNotAllowed, parse_allowed_command, run_in_sandbox

MAX_READ_CHARS = 20000
MAX_LIST_ENTRIES = 300

TOOL_SCHEMAS = {
    "read_file": {
        "name": "read_file",
        "description": "Read a text file from the project. Path is relative to the project root.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    "write_file": {
        "name": "write_file",
        "description": "Create or overwrite a whole file. Only the files declared for this task may be written.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    "list_files": {
        "name": "list_files",
        "description": "List files in the project (recursively), optionally under a folder.",
        "parameters": {
            "type": "object",
            "properties": {"folder": {"type": "string", "description": "Relative folder, default '.'"}},
            "additionalProperties": False,
        },
    },
    "run_tests": {
        "name": "run_tests",
        "description": (
            "Run pytest in the sandbox and return its output. Allowed: 'pytest [-q|-x|-v|--tb=short] [paths]' "
            "or 'python -m pytest ...'."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


class ToolError(Exception):
    """A refused or failed tool call. The message is shown to the model."""


def resolve_in_workspace(workspace: Path, relative_path: str) -> Path:
    """Resolve a relative path inside the workspace or raise ToolError."""
    reason = unsafe_reason(relative_path)
    if reason is not None:
        raise ToolError(f"path {relative_path!r} rejected: {reason}")
    root = workspace.resolve()
    full = (root / normalize(relative_path)).resolve()  # resolve() follows symlinks
    if not full.is_relative_to(root):
        raise ToolError(f"path {relative_path!r} rejected: outside the workspace")
    return full


class Toolbox:
    def __init__(self, workspace: Path, task: Task, test_timeout_seconds: int, container_prefix: str):
        self.workspace = workspace
        self.task = task
        self.allowed_tools = list(task.subagent.tools)
        self.writable = set()
        for path in task.files:
            self.writable.add(normalize(path))
        self.test_timeout_seconds = test_timeout_seconds
        self.container_prefix = container_prefix
        self.files_written: list[str] = []
        self.test_runs = 0

    def schemas(self) -> list[dict]:
        schemas = []
        for name in self.allowed_tools:
            schemas.append(TOOL_SCHEMAS[name])
        return schemas

    async def call(self, name: str, arguments: dict) -> str:
        if name not in self.allowed_tools:
            raise ToolError(f"tool {name!r} is not available to this subagent")
        if name == "read_file":
            return self.read_file(arguments.get("path", ""))
        if name == "write_file":
            return self.write_file(arguments.get("path", ""), arguments.get("content"))
        if name == "list_files":
            return self.list_files(arguments.get("folder", "."))
        if name == "run_tests":
            return await self.run_tests(arguments.get("command", ""))
        raise ToolError(f"unknown tool {name!r}")

    def read_file(self, path: str) -> str:
        full = resolve_in_workspace(self.workspace, path)
        if not full.is_file():
            raise ToolError(f"file not found: {path}")
        text = full.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_READ_CHARS:
            return text[:MAX_READ_CHARS] + "\n... [truncated]"
        return text

    def write_file(self, path: str, content) -> str:
        if not isinstance(content, str):
            raise ToolError("write_file needs 'content' as a string")
        full = resolve_in_workspace(self.workspace, path)
        clean = normalize(path)
        if clean not in self.writable:
            allowed = ", ".join(sorted(self.writable)) or "none"
            raise ToolError(f"write to {path!r} refused: this task may only write: {allowed}")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        if clean not in self.files_written:
            self.files_written.append(clean)
        return f"wrote {clean} ({len(content)} chars)"

    def list_files(self, folder: str) -> str:
        base = resolve_in_workspace(self.workspace, folder or ".") if folder not in ("", ".") else self.workspace.resolve()
        if not base.is_dir():
            raise ToolError(f"folder not found: {folder}")
        root = self.workspace.resolve()
        entries = []
        for path in sorted(base.rglob("*")):
            if not path.is_file() or is_hidden_or_generated(path, root):
                continue
            entries.append(path.relative_to(root).as_posix())
            if len(entries) >= MAX_LIST_ENTRIES:
                entries.append("... [more files not shown]")
                break
        if len(entries) == 0:
            return "(no files)"
        return "\n".join(entries)

    async def run_tests(self, command: str) -> str:
        try:
            parse_allowed_command(command)
        except CommandNotAllowed as error:
            raise ToolError(str(error))
        self.test_runs += 1
        container = f"{self.container_prefix}-{self.task.id}-w{self.test_runs}".replace("_", "-")
        result = await run_in_sandbox(self.workspace, command, self.test_timeout_seconds, container)
        return f"exit code {result.exit_code}\n{result.output}"


def is_hidden_or_generated(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    for part in parts:
        if part.startswith(".") or part == "__pycache__":
            return True
    if path.name == "trace.jsonl":
        return True
    return False
