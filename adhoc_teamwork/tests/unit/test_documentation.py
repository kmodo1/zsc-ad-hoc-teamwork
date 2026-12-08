"""Checks on the repository itself: every file says what it is and how to use it, every
public name has a docstring, and every source file has a unit test file.

Usage:
    pytest adhoc_teamwork/tests/unit/test_documentation.py
"""

import ast
import glob
import os

import pytest

import adhoc_teamwork

PACKAGE = os.path.dirname(os.path.abspath(adhoc_teamwork.__file__))


def _files(pattern):
    """Matching files of the package, relative to it."""
    paths = glob.glob(os.path.join(PACKAGE, "**", pattern), recursive=True)
    return sorted(os.path.relpath(p, PACKAGE) for p in paths if f"{os.sep}results{os.sep}" not in p)


PYTHON = _files("*.py")
SOURCES = [p for p in PYTHON if not p.startswith("tests" + os.sep)]
SHELL = _files("*.sh") + _files("*.sbatch")
CONFIGS = _files("*.yaml")


def _tree(path):
    with open(os.path.join(PACKAGE, path), encoding="utf-8") as f:
        return ast.parse(f.read())


def _comment_header(path):
    """The comment block at the top of a file, after any #! or #SBATCH lines."""
    header = []
    with open(os.path.join(PACKAGE, path), encoding="utf-8") as f:
        for line in f:
            if line.startswith(("#!", "#SBATCH")) or not line.strip():
                continue
            if not line.startswith("#"):
                break
            header.append(line)
    return "".join(header)


def _public_definitions(node, prefix=""):
    """(name, definition) of every public function, class and method."""
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and not child.name.startswith("_"):
            yield prefix + child.name, child
            if isinstance(child, ast.ClassDef):
                yield from _public_definitions(child, f"{child.name}.")


def _unit_test_of(source):
    """evaluation/rollout.py -> tests/unit/evaluation/test_rollout.py"""
    folder, name = os.path.split(source)
    return os.path.join("tests", "unit", folder, f"test_{name}")


@pytest.mark.parametrize("path", PYTHON)
def test_python_files_say_what_they_are_and_how_to_use_them(path):
    header = ast.get_docstring(_tree(path)) or ""
    assert len(header) > 40, "no module docstring"
    assert "Usage" in header, "no usage information in the module docstring"


@pytest.mark.parametrize("path", SHELL + CONFIGS)
def test_scripts_and_configurations_have_a_usage_header(path):
    header = _comment_header(path)
    assert len(header) > 40, "no comment header"
    assert "Usage" in header, "no usage information in the header"


@pytest.mark.parametrize("path", SOURCES)
def test_every_public_name_has_a_docstring(path):
    missing = [name for name, node in _public_definitions(_tree(path)) if not ast.get_docstring(node)]
    assert not missing


@pytest.mark.parametrize("path", [p for p in SOURCES if not p.endswith("__init__.py")])
def test_every_source_file_has_a_unit_test_file(path):
    assert os.path.exists(os.path.join(PACKAGE, _unit_test_of(path)))


@pytest.mark.parametrize("path", [p for p in PYTHON if os.path.basename(p).startswith("test_")])
def test_test_names_are_unique_within_a_file(path):
    """A repeated name would silently replace the earlier test."""
    names = [n.name for n in _tree(path).body if isinstance(n, ast.FunctionDef)]
    assert len(names) == len(set(names))
