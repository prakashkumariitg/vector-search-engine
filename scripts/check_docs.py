"""Checks the Markdown docs against the repository, so a rename or a new ADR can't leave them wrong (ADR 0034).

    python scripts/check_docs.py [ROOT]

Rules, each reported as FILE:LINE: message:
  1. links     every relative link or image, [text](target), points at a file or folder that exists
               (in a git repository: that git would commit, so a git-ignored file that exists only here fails)
               (web links, mailto: and #anchors are skipped; so is anything inside code)
  2. paths     every repository path written in code, `bench/delete_study.py` or a command in a code block, exists
               (local output, git-ignored: data/, build*/, bench/results/; placeholders such as <run>, * or {a,b}
               are skipped)
  3. adrs      docs/decisions/ holds 0001-*.md, 0002-*.md, ... with no gap or repeat; each starts "# N. Title" with
               its own number and has a Status line in its first five lines
  4. listed    every ADR number appears in README.md (the design-decisions list)
Exits 1 if anything is wrong, 0 if not. CI runs it on every push.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

TOP_DIRS = ("include", "src", "tests", "tools", "bench", "scripts", "python", "docs", "examples", ".github")
SKIP_DIRS = {".git", ".venv", "data", "node_modules", "__pycache__"}

# The target of a link or image: "](target)". Matched without its "[text": link text may wrap onto an earlier line.
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
CODE_SPAN = re.compile(r"`([^`]+)`")
PATH = re.compile(r"(?<![\w./-])(?:\./)?((?:" + "|".join(re.escape(d) for d in TOP_DIRS) + r")/[\w./<>*{},$-]*[\w/>*}])")
PLACEHOLDER = re.compile(r"[<>*{},$]|\.\.\.")
ADR_FILE = re.compile(r"^(\d{4})-[a-z0-9-]+\.md$")
ADR_TITLE = re.compile(r"^# (\d+)\. \S")


def markdown_files(root: Path) -> list[Path]:
    """Every .md file under root, skipping local-only folders (data, build output, virtual environments)."""
    out = []
    for p in sorted(root.rglob("*.md")):
        parts = p.relative_to(root).parts[:-1]
        if any(d in SKIP_DIRS or d.startswith("build") for d in parts):
            continue
        out.append(p)
    return out


def git_paths(root: Path) -> set[str] | None:
    """Files git tracks or would add (untracked but not ignored), and their folders; None outside a git repository.
    A git-ignored file exists only on this machine: a link to it is broken in every clone."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, check=True).stdout.decode("utf-8")
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, check=True).stdout.decode("utf-8").strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if Path(top).resolve() != root.resolve():
        return None  # root is inside some other repository (a test's folder): check the files on disk
    paths = {""}
    for f in filter(None, out.split("\0")):
        parts = f.split("/")
        paths.update("/".join(parts[:i]) for i in range(1, len(parts) + 1))
    return paths


def _exists(root: Path, base: Path, target: str, known: set[str] | None) -> bool:
    target = target.split("#", 1)[0]
    if not target:
        return True
    full = (root / target.lstrip("/")) if target.startswith("/") else (base / target)
    if known is None:
        return full.exists()
    rel = os.path.relpath(full, root).replace(os.sep, "/")
    if rel.startswith(".."):
        return full.exists()  # outside the repository
    return os.path.normpath(rel).replace(os.sep, "/").removeprefix(".") in known


LOCAL_OUTPUT = ("data/", "bench/results/")  # made on each machine and git-ignored, like build*/


def _local_path(path: str) -> bool:
    """Paths that are made on each machine, not committed: datasets, raw benchmark output and build output."""
    return path.split("/", 1)[0].startswith("build") or (path + "/").startswith(LOCAL_OUTPUT)


def check_file(root: Path, md: Path, known: set[str] | None = None) -> list[str]:
    """Rules 1 and 2 for one Markdown file. `known`: the paths git would commit (None: what exists on disk)."""
    problems = []
    rel = md.relative_to(root).as_posix()
    in_fence = False
    for n, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        code = [line] if in_fence else CODE_SPAN.findall(line)
        prose = "" if in_fence else CODE_SPAN.sub("", line)
        for target in LINK.findall(prose):
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue
            if not _exists(root, md.parent, target, known):
                problems.append(f"{rel}:{n}: broken link: {target}")
        for span in code:
            for path in PATH.findall(span):
                path = path.rstrip(".")
                if PLACEHOLDER.search(path) or _local_path(path):
                    continue
                if not _exists(root, root, path, known):
                    problems.append(f"{rel}:{n}: no such path: {path}")
    return problems


def check_adrs(root: Path) -> list[str]:
    """Rules 3 and 4."""
    folder = root / "docs" / "decisions"
    if not folder.is_dir():
        return []
    problems = []
    numbers = []
    for f in sorted(folder.glob("*.md")):
        m = ADR_FILE.match(f.name)
        if not m:
            problems.append(f"docs/decisions/{f.name}: name isn't NNNN-title.md")
            continue
        number = int(m.group(1))
        numbers.append(number)
        head = f.read_text(encoding="utf-8").splitlines()[:5]
        title = ADR_TITLE.match(head[0]) if head else None
        if not title or int(title.group(1)) != number:
            problems.append(f"docs/decisions/{f.name}:1: title must start '# {number}. '")
        if not any("Status" in line for line in head):
            problems.append(f"docs/decisions/{f.name}: no Status line in the first five lines")
    for i, number in enumerate(sorted(numbers), 1):
        if number != i:
            problems.append(f"docs/decisions/: expected ADR {i:04d}, found {number:04d} (a gap or a repeat)")
            break
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    for number in sorted(set(numbers)):
        if f"{number:04d}" not in text:
            problems.append(f"README.md: ADR {number:04d} isn't mentioned (add it to the design decisions)")
    return problems


def check(root: Path) -> list[str]:
    problems = []
    known = git_paths(root)
    for md in markdown_files(root):
        problems += check_file(root, md, known)
    return problems + check_adrs(root)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)
    problems = check(root)
    for p in problems:
        print(p)
    files = len(markdown_files(root))
    print(f"check_docs: {files} Markdown files, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
