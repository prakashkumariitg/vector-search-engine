"""scripts/check_docs.py: broken links, missing paths, ADR numbering and the README list (ADR 0034)."""

import shutil
import subprocess
import sys

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
import check_docs  # noqa: E402


def make_repo(root, readme_extra="", adr2_title="# 2. Second", extra_adr=None):
    (root / "bench").mkdir()
    (root / "bench" / "study.py").write_text("", encoding="utf-8")
    (root / "docs" / "decisions").mkdir(parents=True)
    (root / "docs" / "decisions" / "0001-first.md").write_text("# 1. First\n\nDate: x · Status: accepted\n",
                                                               encoding="utf-8")
    (root / "docs" / "decisions" / "0002-second.md").write_text(adr2_title + "\n\nStatus: accepted\n",
                                                                encoding="utf-8")
    if extra_adr:
        (root / "docs" / "decisions" / extra_adr).write_text("# 4. Fourth\n\nStatus: accepted\n", encoding="utf-8")
    (root / "README.md").write_text(
        "# Project\n\nSee [ADR 1](docs/decisions/0001-first.md) and [the study](bench/study.py#L3).\n"
        "Run `python bench/study.py --share 0.1`; results go to `bench/results/<run>`; data in `data/sift/`.\n"
        "Web: [site](https://example.com), [top](#project), `docs/results/x-{1thread,16threads}`.\n"
        "```sh\npython bench/study.py\n[not a link](nowhere.md)\n```\n"
        "Decisions: 0001, 0002.\n" + readme_extra, encoding="utf-8")
    return root


def test_a_correct_repo_passes(tmp_path):
    assert check_docs.check(make_repo(tmp_path)) == []


def test_a_broken_link_is_reported_with_its_line(tmp_path):
    root = make_repo(tmp_path, readme_extra="And [gone](docs/missing.md).\n")
    assert check_docs.check(root) == ["README.md:11: broken link: docs/missing.md"]


def test_a_missing_path_in_code_is_reported(tmp_path):
    root = make_repo(tmp_path, readme_extra="Run `python bench/renamed.py`.\n")
    assert check_docs.check(root) == ["README.md:11: no such path: bench/renamed.py"]


def test_a_missing_path_in_a_code_block_is_reported(tmp_path):
    root = make_repo(tmp_path, readme_extra="```\nbash scripts/gone.sh\n```\n")
    assert check_docs.check(root) == ["README.md:12: no such path: scripts/gone.sh"]


def test_a_link_whose_text_wraps_onto_two_lines_is_checked(tmp_path):
    root = make_repo(tmp_path, readme_extra="See [ADR\n0009](docs/decisions/0009-gone.md).\n")
    assert check_docs.check(root) == ["README.md:12: broken link: docs/decisions/0009-gone.md"]


def test_a_link_in_a_subfolder_resolves_from_that_folder(tmp_path):
    root = make_repo(tmp_path)
    (root / "docs" / "notes.md").write_text("[ADR](decisions/0002-second.md), [bad](decisions/0003.md)\n",
                                           encoding="utf-8")
    assert check_docs.check(root) == ["docs/notes.md:1: broken link: decisions/0003.md"]


def test_an_adr_gap_is_reported(tmp_path):
    root = make_repo(tmp_path, extra_adr="0004-fourth.md", readme_extra="0004\n")
    assert check_docs.check(root) == ["docs/decisions/: expected ADR 0003, found 0004 (a gap or a repeat)"]


def test_an_adr_title_with_the_wrong_number_is_reported(tmp_path):
    root = make_repo(tmp_path, adr2_title="# 3. Second")
    assert check_docs.check(root) == ["docs/decisions/0002-second.md:1: title must start '# 2. '"]


def test_an_adr_missing_from_the_readme_is_reported(tmp_path):
    root = make_repo(tmp_path)
    readme = root / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("0001, 0002", "0001"), encoding="utf-8")
    assert check_docs.check(root) == ["README.md: ADR 0002 isn't mentioned (add it to the design decisions)"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_in_a_git_repository_a_git_ignored_file_counts_as_missing(tmp_path):
    # Gate B-final session 2: ".gitignore: build-*/" also matched docs/results/build-threads-20261220, so a link to it
    # worked on the machine that wrote it and was broken in every clone.
    root = make_repo(tmp_path, readme_extra="[raw](docs/results/build-threads/run.txt), `docs/results/kept.txt`\n")
    (root / "docs" / "results" / "build-threads").mkdir(parents=True)
    (root / "docs" / "results" / "build-threads" / "run.txt").write_text("", encoding="utf-8")
    (root / "docs" / "results" / "kept.txt").write_text("", encoding="utf-8")
    assert check_docs.check(root) == []  # not a repository yet: what's on disk counts
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("build-*/\n", encoding="utf-8")
    assert check_docs.check(root) == ["README.md:11: broken link: docs/results/build-threads/run.txt"]
    (root / ".gitignore").write_text("/build-*/\n", encoding="utf-8")
    assert check_docs.check(root) == []


def test_the_repository_docs_pass():
    assert check_docs.check(REPO) == []
