"""CSS classes must be used by the HTML of the same task."""

import asyncio

from dag_agent.checker import Checker
from dag_agent.css_check import unused_css_classes
from tests.helpers import fake_settings, make_task

FILES = ["page.html", "style.css"]


def unused(tmp_path, html: str, css: str) -> list[str]:
    (tmp_path / "page.html").write_text(html)
    (tmp_path / "style.css").write_text(css)
    return unused_css_classes(tmp_path, FILES)


def test_class_selector_does_not_match_a_tag_name(tmp_path):
    assert unused(tmp_path, "<nav></nav>", ".nav{margin:.5rem}") == ["nav"]


def test_used_classes_and_tag_selectors_are_fine(tmp_path):
    css = '/* .old {} */ @import url("a.css"); nav a{color:red} @media (max-width: 40.5em){.nav .link:hover{top:0}}'
    assert unused(tmp_path, '<nav class="nav"><a class="btn link">x</a></nav>', css) == []


def test_jinja_and_script_classes_are_understood(tmp_path):
    html = """<p class="flash flash-{{ kind }}"></p><b class="{{ category }}"></b>
    <a class="tab {% if on %}current{% endif %}"></a><script>x.classList.add('open')</script>"""
    css = ".flash-error{} .success{} .current{} .open{} .card{}"
    assert unused(tmp_path, html, css) == ["card"]


def test_css_without_html_in_the_task_is_not_checked(tmp_path):
    (tmp_path / "style.css").write_text(".x{}")
    assert unused_css_classes(tmp_path, ["style.css"]) == []


def test_checker_fails_the_task_without_asking_the_reviewer(tmp_path):
    (tmp_path / "page.html").write_text("<main></main>")
    (tmp_path / "style.css").write_text(".main{}")
    task = make_task("ui")
    task.files = FILES
    result = asyncio.run(Checker(None, fake_settings(), tmp_path, "r").check(task))
    assert not result.passed
    assert ".main" in result.output
