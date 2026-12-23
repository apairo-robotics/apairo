"""MkDocs hook behind the Ecosystem tab.

The pages under ``docs/ecosystem/`` document the satellite packages from their
own repositories, checked out beside this one (or under
``$APAIRO_SATELLITES``). The hook points mkdocstrings and the snippets
extension at those checkouts and expands three markers:

``<!-- examples: <repo> -->``
    every script of ``<repo>/examples``, included as it is;
``<!-- run: <repo> -->``
    the same, each script also run on the ``mini_semantic_kitti`` fixture and
    followed by its output (a script that fails, fails the build);
``<!-- only: <path> -->`` ... ``<!-- end -->``
    kept only when the checkout has ``<path>``: what a satellite's ``main``
    does not hold yet is left out instead of breaking the build.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority
from mkdocs.structure.files import File

CORE = Path(__file__).resolve().parents[1]
FIXTURE = CORE / "test" / "assets" / "mini_semantic_kitti"
FIGURE_SCRIPT = CORE / "docs_hooks" / "bev.py"
FIGURE = "ecosystem/augmentation_bev.png"
SATELLITES = ("apairo_ros", "apairo_transform", "apairo_preprocess", "apairo_visu")

_ONLY = re.compile(r"<!-- only: (\S+) -->\n(.*?)<!-- end -->\n", re.DOTALL)
_EXAMPLES = re.compile(r"<!-- (examples|run): (\w+) -->")


def satellites_root() -> Path:
    """The folder that holds the satellite checkouts."""
    root = os.environ.get("APAIRO_SATELLITES")
    return Path(root).expanduser().resolve() if root else CORE.parent


@event_priority(50)  # before mkdocstrings reads its configuration
def on_config(config):
    root = satellites_root()
    missing = [n for n in SATELLITES if not (root / n / n / "__init__.py").is_file()]
    if missing:
        clones = "\n".join(
            f"  git clone https://github.com/apairo-robotics/{n} {root / n}"
            for n in missing
        )
        raise PluginError(
            f"The Ecosystem pages are built from the satellite repositories, "
            f"and {', '.join(missing)} not found in {root}.\n"
            f"Clone them beside this repository:\n{clones}\n"
            f"or set APAIRO_SATELLITES to the folder that holds them."
        )
    python = config.plugins["mkdocstrings"].config["handlers"]["python"]
    python["paths"] = [".", *(str(root / n) for n in SATELLITES)]
    config.mdx_configs["pymdownx.snippets"]["base_path"] = [str(CORE), str(root)]
    config.watch.extend(str(root / n) for n in SATELLITES)
    return config


def _run(script: Path, args: list[str], cwd: Path, path: Path) -> str:
    """Run *script* with the checkout *path* importable; its standard output."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(path), env.get("PYTHONPATH")) if p
    )
    done = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )
    if done.returncode:
        raise PluginError(f"{script} failed:\n{done.stderr}")
    return done.stdout.rstrip()


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" if line else "" for line in text.splitlines())


def _source(title: str, path: str) -> str:
    """A collapsed block holding the file at *path*, relative to a snippet base."""
    return f'??? example "{title}"\n\n' + _indent(f'```python\n--8<-- "{path}"\n```')


def _summary(script: Path) -> str:
    doc = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8")))
    if not doc:
        return ""
    return doc.strip().splitlines()[0].replace("`", "").replace('"', "'")


def _examples(repo: str, run: bool) -> str:
    root = satellites_root()
    folder = root / repo / "examples"
    scripts = sorted(folder.rglob("*.py"))
    if not scripts:
        raise PluginError(f"No example found in {folder}")
    blocks = []
    with tempfile.TemporaryDirectory() as tmp:
        if run:  # on a copy: opening a dataset may write beside it
            shutil.copytree(FIXTURE, Path(tmp) / FIXTURE.name)
        for script in scripts:
            name = script.relative_to(folder).as_posix()
            summary = _summary(script)
            source = f"{repo}/examples/{name}"
            if not run or script.name.startswith("_"):
                title = f"{name}: {summary}" if summary else name
                blocks.append(_source(title, source))
                continue
            args = [FIXTURE.name, "--dataset", "semantic_kitti"]
            output = _run(script, args, Path(tmp), root / repo)
            blocks.append(
                f"### {name}\n\n{summary}\n\n{_source('Source', source)}\n\n"
                f"```console\n$ python examples/{name} {' '.join(args)}\n"
                f"{output}\n```"
            )
    return "\n\n".join(blocks)


def on_files(files, config):
    """Draw the figure of the apairo_transform page, from the same fixture."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(FIXTURE, Path(tmp) / FIXTURE.name)
        out = Path(tmp) / "figure.png"
        _run(
            FIGURE_SCRIPT,
            [FIXTURE.name, str(out)],
            Path(tmp),
            satellites_root() / "apairo_transform",
        )
        files.append(File.generated(config, FIGURE, content=out.read_bytes()))
    return files


# A satellite's docstrings are linted in its repository: a type missing there
# must not break the core's strict build.
_QUIET = "    options:\n      docstring_options:\n        warnings: false\n"


def on_page_markdown(markdown, page, config, files):
    if not page.file.src_uri.startswith("ecosystem/"):
        return markdown
    root = satellites_root()
    markdown = _ONLY.sub(
        lambda m: m.group(2) if (root / m.group(1)).exists() else "", markdown
    )
    markdown = markdown.replace("    options:\n", _QUIET)
    return _EXAMPLES.sub(
        lambda m: _examples(m.group(2), run=m.group(1) == "run"), markdown
    )
