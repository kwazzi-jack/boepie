"""Publishing to PyPI: the workflows agree with what the indexes were told.

Adapted from kennis's `tests/test_release.py` (Brian, 2026-12-10: the same
CI/CD as kennis). The trusted publishers registered on PyPI and TestPyPI
match a workflow by its file name and environment; a renamed file or
environment fails at upload time, after a release has been announced. No
other test sees that agreement.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parent.parent
WORKFLOWS = REPOSITORY / ".github" / "workflows"

type Workflow = dict[str, object]
type Job = dict[str, object]

# What each publisher was registered with, written by hand: deriving it from
# the workflow files would make this test agree with whatever they say.
# Changing either side means changing the registration on the index.
PUBLISHERS: dict[str, tuple[str, str]] = {
    "rehearse.yml": ("testpypi", "https://test.pypi.org/legacy/"),
    "release.yml": ("pypi", ""),
}


def _workflow(name: str) -> Workflow:
    loaded = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _jobs(workflow: Workflow) -> dict[str, Job]:
    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)
    return jobs


def _run_scripts(job: Job) -> list[str]:
    steps = job.get("steps", [])
    assert isinstance(steps, list)
    return [step["run"] for step in steps if "run" in step]


def _permissions(holder: Workflow | Job) -> dict[str, str]:
    permissions = holder.get("permissions") or {}
    assert isinstance(permissions, dict)
    return permissions


@pytest.mark.parametrize("name", sorted(PUBLISHERS))
def test_only_the_publishing_job_can_mint_an_upload_token(name: str) -> None:
    """`id-token: write` is the whole credential. A workflow-level grant
    would hand it to the build job too, which runs the project's own build
    backend on whatever the ref contains."""
    workflow = _workflow(name)
    assert "id-token" not in _permissions(workflow)
    holders = [
        job_name
        for job_name, job in _jobs(workflow).items()
        if _permissions(job).get("id-token") == "write"
    ]
    assert len(holders) == 1, holders
    publisher = _jobs(workflow)[holders[0]]
    environment, publish_url = PUBLISHERS[name]
    declared = publisher.get("environment")
    # GitHub accepts the environment as a bare name or as a mapping with one.
    declared_name = declared.get("name") if isinstance(declared, dict) else declared
    assert declared_name == environment
    (upload,) = [script for script in _run_scripts(publisher) if "uv publish" in script]
    if publish_url:
        assert publish_url in upload
    else:
        assert "--publish-url" not in upload


def test_a_release_refuses_a_tag_that_is_not_the_project_s_version() -> None:
    """kennis #175: a tag on a commit whose `pyproject.toml` says something
    else. PyPI would accept the upload under the file's version and the tag
    would name a release that does not exist."""
    scripts = [
        script for job in _jobs(_workflow("release.yml")).values() for script in _run_scripts(job)
    ]
    assert any("uv version --short" in script and "GITHUB_REF_NAME" in script for script in scripts)


def test_a_release_is_built_only_from_a_commit_whose_tests_passed() -> None:
    """kennis v0.12.5 and v0.12.6 reached PyPI from commits whose tests had
    failed. The build waits on a job that finds a successful `tests.yml`
    run for the tagged commit; it reads the result rather than running the
    suite again."""
    jobs = _jobs(_workflow("release.yml"))
    needs = jobs["build"].get("needs")
    required = [needs] if isinstance(needs, str) else list(needs or [])
    assert required, "the build waits for nothing"
    checks = [
        script
        for name in required
        for script in _run_scripts(jobs[name])
        if "workflows/tests.yml/runs" in script
        and "head_sha=$GITHUB_SHA" in script
        # The comparison itself: "success" alone is also in the refusal's words.
        and "grep -qx success" in script
    ]
    assert checks, required


def _matrix_pairs(job: Job) -> set[tuple[str, str]]:
    """The (os, python) pairs a job's matrix runs, with `include` added."""
    strategy = job.get("strategy")
    if not isinstance(strategy, dict):
        return set()
    matrix = strategy["matrix"]
    assert isinstance(matrix, dict)
    crossed = {
        (str(os_name), str(python))
        for os_name in matrix.get("os", [])
        for python in matrix.get("python", [])
    }
    included = {(str(entry["os"]), str(entry["python"])) for entry in matrix.get("include", [])}
    return crossed | included


def test_the_rehearsal_installs_on_every_pair_the_tests_run_on() -> None:
    """The tests install from the lock; the rehearsal resolves afresh from
    the indexes, so it is where a dependency with no wheel for one Python
    shows. It must cover every (os, python) the tests claim."""
    tested = _matrix_pairs(_jobs(_workflow("tests.yml"))["test"])
    rehearsed = _matrix_pairs(_jobs(_workflow("rehearse.yml"))["install"])
    assert len(tested) >= 4, "the test matrix is smaller than this test assumes"
    assert rehearsed == tested


def test_the_tests_run_on_every_python_the_project_admits() -> None:
    """kennis concern #364: a version `requires-python` admits but nothing
    runs. 3.12, 3.13 and 3.14 under `>=3.12,<3.15`."""
    pythons = {python for _, python in _matrix_pairs(_jobs(_workflow("tests.yml"))["test"])}
    assert pythons == {"3.12", "3.13", "3.14"}
