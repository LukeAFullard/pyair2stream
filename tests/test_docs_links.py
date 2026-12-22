"""
Every relative link and image in the documentation points at a file that exists, and every
link to a section (#anchor) points at a heading that exists (GitHub's anchor rules).
"""

import glob
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = sorted({os.path.join(REPO, p) for p in ("README.md", "USER_GUIDE.md", "CHANGELOG.md")}
              | set(glob.glob(os.path.join(REPO, "docs", "*.md")))
              | set(glob.glob(os.path.join(REPO, "examples", "*", "README.md")))
              | set(glob.glob(os.path.join(REPO, "data", "*", "README.md")))
              | {os.path.join(REPO, "examples", "README.md"), os.path.join(REPO, "validation", "README.md")})
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
# README.md is also the project's page on PyPI, where relative links do not work, so its links
# to the repository's files are full addresses. They are checked like the relative ones.
REPO_URL = "https://github.com/LukeAFullard/pyair2stream/blob/main/"


def _anchor(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation removed, spaces as hyphens."""
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(path: str) -> set:
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"```.*?```", "", f.read(), flags=re.S)
    return {_anchor(m.group(1)) for m in re.finditer(r"^#+\s+(.*)$", text, flags=re.M)}


def _links(path: str):
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"```.*?```", "", f.read(), flags=re.S)
    for target in LINK.findall(text):
        if target.startswith(REPO_URL) or not re.match(r"[a-z]+:", target):
            yield target


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: os.path.relpath(p, REPO))
def test_relative_links_and_anchors_resolve(doc):
    problems = []
    for target in _links(doc):
        file_part, _, anchor = target.partition("#")
        if target.startswith(REPO_URL):
            dest = os.path.normpath(os.path.join(REPO, file_part[len(REPO_URL):]))
        else:
            dest = os.path.normpath(os.path.join(os.path.dirname(doc), file_part)) if file_part else doc
        if not os.path.exists(dest):
            problems.append(f"missing file: {target}")
        elif anchor and dest.endswith(".md") and anchor not in _anchors(dest):
            problems.append(f"missing section: {target}")
    assert not problems, f"{os.path.relpath(doc, REPO)}: " + "; ".join(problems)


def test_the_readme_has_no_relative_file_links_so_it_works_on_pypi():
    relative = [t for t in _links(os.path.join(REPO, "README.md")) if not t.startswith((REPO_URL, "#"))]
    assert not relative
    assert sum(1 for t in _links(os.path.join(REPO, "README.md")) if t.startswith(REPO_URL)) > 20
