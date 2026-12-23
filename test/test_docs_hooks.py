"""The MkDocs hook of the Ecosystem pages (docs_hooks/ecosystem.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mkdocs")

from mkdocs.exceptions import PluginError  # noqa: E402

_PATH = Path(__file__).resolve().parents[1] / "docs_hooks" / "ecosystem.py"
_SPEC = importlib.util.spec_from_file_location("docs_ecosystem_hook", _PATH)
hook = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hook)


@pytest.fixture
def satellites(tmp_path, monkeypatch):
    monkeypatch.setenv("APAIRO_SATELLITES", str(tmp_path))
    examples = tmp_path / "apairo_transform" / "examples"
    examples.mkdir(parents=True)
    return tmp_path


def _render(markdown):
    page = SimpleNamespace(file=SimpleNamespace(src_uri="ecosystem/page.md"))
    return hook.on_page_markdown(markdown, page, config=None, files=None)


def test_missing_checkout_is_named(satellites):
    with pytest.raises(PluginError, match="APAIRO_SATELLITES") as err:
        hook.on_config(config=None)
    for name in hook.SATELLITES:
        assert f"apairo-robotics/{name}" in str(err.value)


def test_only_block_follows_the_checkout(satellites):
    block = "<!-- only: apairo_ros/live -->\nlive\n<!-- end -->\n"
    assert "live" not in _render(block)
    (satellites / "apairo_ros" / "live").mkdir(parents=True)
    assert _render(block) == "live\n"


def test_examples_are_included_not_copied(satellites):
    script = satellites / "apairo_transform" / "examples" / "one.py"
    script.write_text('"""Say one."""\nprint("only in the file")\n', encoding="utf-8")
    page = _render("<!-- examples: apairo_transform -->")
    assert '--8<-- "apairo_transform/examples/one.py"' in page
    assert "only in the file" not in page


def test_run_shows_the_output(satellites):
    script = satellites / "apairo_transform" / "examples" / "one.py"
    script.write_text('import sys\nprint("ran on", sys.argv[1])\n', encoding="utf-8")
    assert "\nran on mini_semantic_kitti\n" in _render("<!-- run: apairo_transform -->")


def test_failing_example_fails_the_build(satellites):
    script = satellites / "apairo_transform" / "examples" / "one.py"
    script.write_text('raise ValueError("wrong example")\n', encoding="utf-8")
    with pytest.raises(PluginError, match="wrong example"):
        _render("<!-- run: apairo_transform -->")
