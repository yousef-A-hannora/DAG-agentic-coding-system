"""Finds CSS classes that no HTML element uses.

A model can write `.nav { ... }` while the page has `<nav>` without class="nav".
The file loads, but the rule does nothing. A reviewer who only reads the files
misses this easily, so it is checked by code.
"""

import re
from fnmatch import fnmatchcase
from pathlib import Path

from dag_agent.tools import resolve_in_workspace

CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
CSS_RULE_START = re.compile(r"([^{}]*)\{")
CSS_CLASS = re.compile(r"\.([A-Za-z_][\w-]*)")
CLASS_ATTRIBUTE = re.compile(r"""\bclass\s*=\s*(?:"([^"]*)"|'([^']*)')""")
JINJA_VALUE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
JINJA_BLOCK = re.compile(r"\{%.*?%\}", re.DOTALL)
SCRIPT_BLOCK = re.compile(r"<script\b[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)
QUOTED_TEXT = re.compile(r"""["'`]([^"'`]*)["'`]""")

# class="{{ category }}" can become any of these at run time.
DYNAMIC_CLASSES = {"success", "error", "info", "warning", "danger", "message", "active"}


def unused_css_classes(workspace: Path, files: list[str]) -> list[str]:
    """Classes styled in the task's CSS files but used by none of its HTML or JS files."""
    css = read_all(workspace, files, ".css")
    html = read_all(workspace, files, ".html")
    if css == "" or html == "":
        return []
    used = classes_in_html(html) | classes_in_scripts(html, read_all(workspace, files, ".js"))
    unused = []
    for name in sorted(classes_in_css(css)):
        if not is_used(name, used):
            unused.append(name)
    return unused


def read_all(workspace: Path, files: list[str], suffix: str) -> str:
    parts = []
    for path in files:
        if path.lower().endswith(suffix):
            parts.append(resolve_in_workspace(workspace, path).read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def classes_in_css(css: str) -> set[str]:
    names = set()
    for match in CSS_RULE_START.finditer(CSS_COMMENT.sub("", css)):
        selector = match.group(1).split(";")[-1].strip()  # drop "@import ...;" before a selector
        if not selector.startswith("@"):
            names.update(CSS_CLASS.findall(selector))
    return names


def classes_in_html(html: str) -> set[str]:
    """Class names in use. A Jinja value becomes "*", so "flash-{{ kind }}" matches .flash-error."""
    text = JINJA_BLOCK.sub(" ", JINJA_VALUE.sub("*", html))
    names = set()
    for match in CLASS_ATTRIBUTE.finditer(text):
        names.update((match.group(1) or match.group(2) or "").split())
    return names


def classes_in_scripts(html: str, js: str) -> set[str]:
    """Any quoted word in JavaScript may be a class name, e.g. classList.add("open")."""
    names = set()
    for script in SCRIPT_BLOCK.findall(html) + [js]:
        for text in QUOTED_TEXT.findall(script):
            names.update(text.split())
    return names


def is_used(name: str, used: set[str]) -> bool:
    if name in used:
        return True
    for pattern in used:
        if pattern == "*":
            if name in DYNAMIC_CLASSES:
                return True
        elif "*" in pattern and fnmatchcase(name, pattern):
            return True
    return False
