"""Pinned review inputs and lifecycle shared by the CLI and MCP surfaces."""

from __future__ import annotations

from pathlib import Path

import pytest

from quorum import review

pytestmark = pytest.mark.asyncio


async def test_pr_metadata_pins_one_snapshot_and_preserves_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    base, head = "a" * 40, "b" * 40

    async def metadata(cwd: Path, *args: str):
        calls.append((cwd, args))
        if args[:3] == ("gh", "pr", "view"):
            assert args[3] == "https://github.com/owner/project/pull/7"
            return {
                "title": "Change behavior",
                "body": "Review it",
                "baseRefOid": base,
                "headRefOid": head,
                "url": "https://github.com/owner/project/pull/7",
            }
        assert args[:3] == ("gh", "repo", "view")
        return {"url": "https://github.com/owner/project"}

    monkeypatch.setattr(review, "_metadata", metadata)
    pinned = await review.pin_review_target(
        "https://github.com/owner/project/pull/7", tmp_path
    )
    assert pinned is not None
    assert pinned.pinned.base == base
    assert pinned.pinned.head == head
    assert pinned.pinned.pr_number == 7
    assert pinned.pinned.fetch_url == "https://github.com/owner/project.git"
    assert pinned.subject == "Change behavior\n\nReview it"
    assert len(calls) == 2


async def test_pinned_review_reads_head_and_full_overcap_diff_then_cleans(
    tmp_path: Path,
) -> None:
    from quorum.agents import Agent, AgentResult
    from tests.test_review_material import commit_all, git, init_repo, write

    repo = init_repo(tmp_path / "repo")
    deleted = "".join(f"deleted line {i}\n" for i in range(10000))
    write(repo, "deleted.txt", deleted)
    write(repo, "old.txt", "rename this file\n")
    base = commit_all(repo, "base")
    (repo / "deleted.txt").unlink()
    (repo / "old.txt").rename(repo / "renamed.txt")
    write(repo, "new.txt", "pinned head\n")
    head = commit_all(repo, "head")
    git(repo, "checkout", "--detach", base)
    write(repo, "old.txt", "uncommitted host content\n")
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    read_paths: list[tuple[Path, Path]] = []

    class Reader(Agent):
        name = "reader"

        async def run(self, prompt: str, cwd: str) -> AgentResult:
            import re

            tree = Path(cwd)
            match = re.search(r"Full diff artifact: ([^\n]+)", prompt)
            assert match is not None
            artifact = Path(match[1])
            assert tree != repo
            assert (tree / "new.txt").read_text() == "pinned head\n"
            assert (tree / "renamed.txt").read_text() == "rename this file\n"
            assert not (tree / "deleted.txt").exists()
            full_diff = artifact.read_text()
            assert "-deleted line 9999" in full_diff
            assert "rename from old.txt" in full_diff
            assert len(full_diff.encode()) > review.REVIEW_DIFF_MAX_BYTES
            assert "-deleted line 9999" not in prompt
            assert "host scope" in prompt
            read_paths.append((tree, artifact))
            return AgentResult(agent=self.name, output="read both inputs")

    result = await review.run_pinned_review(
        request,
        cwd=repo,
        agents=[Reader()],
        scope_text="host scope",
        location=tmp_path / "prepared",
        rounds=2,
        no_context=True,
    )
    assert result is not None and len(result) == 2
    assert len(read_paths) == 2
    assert all(not p.exists() for paths in read_paths for p in paths)
    assert (repo / "old.txt").read_text() == "uncommitted host content\n"
    assert len(git(repo, "worktree", "list", "--porcelain").split("worktree ")) == 2


@pytest.mark.parametrize("target", [None, "", "working", "all", " all "])
async def test_nonexplicit_target_stays_with_working_tree_resolver(
    target: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unexpected_metadata(*args):
        pytest.fail("working-tree targets must not consult GitHub")

    monkeypatch.setattr(review, "_metadata", unexpected_metadata)
    assert await review.pin_review_target(target, tmp_path) is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("url", "https://github.com/other/project/pull/7", "does not match cwd"),
        ("url", "https://github.com/owner/project/pull/8", "matching PR URL"),
        ("headRefOid", "b" * 12, "valid headRefOid"),
        ("baseRefOid", "--all", "valid baseRefOid"),
        ("body", None, "title/body text"),
    ],
)
async def test_pr_snapshot_refuses_wrong_repository_or_invalid_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    async def metadata(cwd, *args):
        if args[:3] == ("gh", "repo", "view"):
            return {"url": "https://github.com/owner/project"}
        data = {
            "title": "Change behavior",
            "body": "Review it",
            "baseRefOid": "a" * 40,
            "headRefOid": "b" * 40,
            "url": "https://github.com/owner/project/pull/7",
        }
        data[field] = value
        return data

    monkeypatch.setattr(review, "_metadata", metadata)
    with pytest.raises(review.material.MaterialError, match=message):
        await review.pin_review_target("pr:7", tmp_path)


async def test_metadata_subprocess_ignores_inherited_repository_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "metadata.sh"
    script.write_text(
        "#!/bin/sh\n"
        'if test "${GIT_DIR+x}" = x || test "${GIT_WORK_TREE+x}" = x '
        '|| test "${GH_REPO+x}" = x; then exit 9; fi\n'
        "printf '%s\\n' '{\"url\":\"https://github.com/owner/project\"}'\n"
    )
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong.git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "wrong-worktree"))
    monkeypatch.setenv("GH_REPO", "other/project")
    result = await review._metadata(tmp_path, "/bin/sh", str(script))
    assert result == {"url": "https://github.com/owner/project"}


async def test_empty_pinned_diff_skips_seats_and_removes_material(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_review_material import git, simple_repo

    repo, _, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{head}..{head}", repo)
    assert request is not None

    async def unexpected_seats(**kwargs):
        pytest.fail("an empty pinned diff must not start seats")

    monkeypatch.setattr(review, "run_mode", unexpected_seats)
    location = tmp_path / "prepared"
    assert (
        await review.run_pinned_review(
            request, cwd=repo, agents=[], scope_text="", location=location
        )
        is None
    )
    assert list(location.iterdir()) == []
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


async def test_cancelling_one_review_keeps_the_other_review_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from tests.test_review_material import git, simple_repo

    repo, base, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    active: list[Path] = []
    started = asyncio.Queue()
    release = asyncio.Event()

    async def blocked_rounds(**kwargs):
        tree = kwargs["cwd"]
        assert kwargs["context_cwd"] == repo
        active.append(tree)
        await started.put(tree)
        await release.wait()
        assert (tree / "b.txt").read_text() == "bee\n"
        assert (tree.parent / "artifact" / "review.diff").is_file()
        return []

    monkeypatch.setattr(review, "run_mode", blocked_rounds)
    prepared_dir = tmp_path / "prepared"
    first = asyncio.create_task(
        review.run_pinned_review(
            request, cwd=repo, agents=[], scope_text="", location=prepared_dir
        )
    )
    second = None
    try:
        first_tree = await asyncio.wait_for(started.get(), 5)
        second = asyncio.create_task(
            review.run_pinned_review(
                request, cwd=repo, agents=[], scope_text="", location=prepared_dir
            )
        )
        second_tree = await asyncio.wait_for(started.get(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not first_tree.exists()
        assert second_tree.is_dir()
        assert (second_tree.parent / "artifact" / "review.diff").is_file()
        release.set()
        assert await second == []
        assert not second_tree.exists()
        assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    finally:
        first.cancel()
        if second is not None:
            second.cancel()
        await asyncio.gather(
            first, *([second] if second is not None else []), return_exceptions=True
        )


async def test_round_failure_removes_material_before_returning_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_review_material import git, simple_repo

    repo, base, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    paths = []

    async def failed_rounds(**kwargs):
        tree = kwargs["cwd"]
        paths.extend([tree, tree.parent / "artifact"])
        assert all(path.exists() for path in paths)
        raise RuntimeError("round failed")

    monkeypatch.setattr(review, "run_mode", failed_rounds)
    with pytest.raises(RuntimeError, match="round failed"):
        await review.run_pinned_review(
            request,
            cwd=repo,
            agents=[],
            scope_text="",
            location=tmp_path / "prepared",
        )
    assert paths and all(not path.exists() for path in paths)
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


@pytest.mark.parametrize("helper", [False, True])
async def test_artifact_binding_copies_gemini_seat_for_each_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: bool
) -> None:
    from quorum.agents.gemini_cli import GeminiCliAgent
    from quorum.agents.seat_helper import SeatHelperAgent
    from tests.test_review_material import simple_repo

    repo, base, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    seat = (
        SeatHelperAgent("gemini", model="test-model")
        if helper
        else GeminiCliAgent(model="test-model")
    )
    seat.extra_read_dirs = ("already-granted",)
    bound_dirs = []

    async def inspect_bound_seat(**kwargs):
        candidate = kwargs["agents"][0]
        assert candidate is not seat
        assert candidate.extra_read_dirs[0] == "already-granted"
        artifact = Path(candidate.extra_read_dirs[-1])
        assert (artifact / "review.diff").is_file()
        bound_dirs.append(artifact)
        return []

    monkeypatch.setattr(review, "run_mode", inspect_bound_seat)
    for _ in range(2):
        await review.run_pinned_review(
            request,
            cwd=repo,
            agents=[seat],
            scope_text="",
            location=tmp_path / "prepared",
        )
    assert seat.extra_read_dirs == ("already-granted",)
    assert len(set(bound_dirs)) == 2


async def test_artifact_binding_grants_only_diff_file_to_copied_opencode_seat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quorum.agents.opencode import OpenCodeAgent
    from tests.test_review_material import simple_repo

    repo, base, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    seat = OpenCodeAgent(model="openrouter/test/model")
    seat.extra_read_files = ()

    async def inspect_bound_seat(**kwargs):
        candidate = kwargs["agents"][0]
        assert candidate is not seat
        assert len(candidate.extra_read_files) == 1
        path = Path(candidate.extra_read_files[0])
        assert path.name == "review.diff"
        assert path.is_file()
        return []

    monkeypatch.setattr(review, "run_mode", inspect_bound_seat)
    await review.run_pinned_review(
        request, cwd=repo, agents=[seat], scope_text="", location=tmp_path / "prepared"
    )
    assert seat.extra_read_files == ()


async def test_pinned_review_uses_supplied_job_id_for_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_review_material import git, simple_repo

    repo, base, head = simple_repo(tmp_path)
    request = await review.pin_review_target(f"{base}..{head}", repo)
    assert request is not None
    seen: list[Path] = []
    prompts: list[str] = []

    async def inspect_worktree(**kwargs):
        seen.append(Path(kwargs["cwd"]))
        prompts.append(kwargs["prompt"])
        return []

    monkeypatch.setattr(review, "run_mode", inspect_worktree)
    location = tmp_path / "prepared"
    await review.run_pinned_review(
        request,
        cwd=repo,
        agents=[],
        scope_text="",
        location=location,
        job_id="4d618d8bca334e579265c75368944e4e",
    )
    expected = (
        location
        / "4d618d8bca334e579265c75368944e4e"
        / "cq-4d618d8bca334e579265c75368944e4e"
    ).resolve()
    assert seen == [expected]
    assert len(prompts) == 1
    assert "Read the artifact" not in prompts[0]
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
