"""Helpers for the relative file paths that appear in plans and tool calls."""

from pathlib import PurePosixPath


def normalize(path: str) -> str:
    """Return a path with forward slashes and no leading './'."""
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return str(PurePosixPath(cleaned)) if cleaned else ""


def unsafe_reason(path: str) -> str | None:
    """Return why a relative path is unsafe, or None if it is fine."""
    cleaned = path.strip().replace("\\", "/")
    if cleaned == "":
        return "empty path"
    if cleaned.startswith("/"):
        return "absolute path"
    if len(cleaned) >= 2 and cleaned[1] == ":":
        return "drive letter"
    parts = cleaned.split("/")
    if ".." in parts:
        return "contains '..'"
    return None


def is_inside(path: str, folder: str) -> bool:
    """True if `path` equals `folder` or lies under it (both normalized)."""
    path = normalize(path)
    folder = normalize(folder)
    if folder in ("", "."):
        return True
    return path == folder or path.startswith(folder + "/")
