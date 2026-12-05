"""The reviewed material: a detached worktree at the pinned head plus the full
diff, built without running any hook or filter and without moving the user's
refs, index, checkout, or FETCH_HEAD."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Literal

import pytest

from quorum import review_material as rm

pytestmark = pytest.mark.asyncio


def git(cwd: Path, *args: str, check: bool = True) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
    )
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def init_repo(path: Path, *, hooks: bool = False) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    # Pin hooksPath locally either way: a global core.hooksPath would win.
    if hooks:
        git(path, "config", "core.hooksPath", str(path / ".git" / "hooks"))
    else:
        empty = path.parent / f"{path.name}-nohooks"
        empty.mkdir()
        git(path, "config", "core.hooksPath", str(empty))
    return path


def commit_all(repo: Path, message: str = "c") -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


def write(repo: Path, name: str, text: str) -> None:
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def simple_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = init_repo(tmp_path / "repo")
    write(repo, "a.txt", "one\n")
    base = commit_all(repo, "base")
    write(repo, "a.txt", "one\ntwo\n")
    write(repo, "b.txt", "bee\n")
    head = commit_all(repo, "head")
    return repo, base, head


def target(
    base: str,
    head: str,
    kind: Literal["pr", "two_dot", "three_dot"] = "three_dot",
    **kw,
) -> rm.PinnedTarget:
    return rm.PinnedTarget(kind=kind, base=base, head=head, **kw)


def user_state(repo: Path) -> dict[str, object]:
    index = repo / ".git" / "index"
    fetch_head = repo / ".git" / "FETCH_HEAD"
    return {
        "refs": git(
            repo, "for-each-ref", "--format=%(refname) %(objectname)", "refs/heads"
        ),
        "tags": git(repo, "tag", "--list"),
        "head": git(repo, "rev-parse", "HEAD"),
        "index": index.read_bytes() if index.exists() else None,
        "fetch_head": fetch_head.read_bytes() if fetch_head.exists() else None,
    }


def code_quorum_refs(repo: Path) -> str:
    return git(repo, "for-each-ref", "refs/code-quorum")


def registrations(repo: Path) -> list[str]:
    wt = repo / ".git" / "worktrees"
    return sorted(p.name for p in wt.iterdir()) if wt.is_dir() else []


# ---- worktree content: no filter, no hook ---------------------------------


async def test_filter_never_runs_and_status_is_clean(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    marker = tmp_path / "filter-ran"
    write(repo, ".gitattributes", "x.txt filter=rec\n")
    write(repo, "x.txt", "raw committed bytes\n")
    base = commit_all(repo, "base")
    write(repo, "y.txt", "other\n")
    head = commit_all(repo, "head")
    # The drivers are configured AFTER the commit so committing ran neither.
    cmd = f"touch {marker}; cat"
    git(repo, "config", "filter.rec.smudge", cmd)
    git(repo, "config", "filter.rec.clean", cmd)
    git(repo, "config", "filter.rec.required", "true")  # as git-lfs sets it
    assert not marker.exists()

    material = await rm.prepare(
        repo, target(base, head), job_id="job1", location=tmp_path / "loc"
    )

    assert not marker.exists(), "preparation ran a configured filter"
    assert (material.worktree / "x.txt").read_bytes() == b"raw committed bytes\n"
    assert git(material.worktree, "status", "--porcelain") == ""
    assert not marker.exists(), "a plain `git status` in the worktree ran a filter"
    await rm.cleanup(repo, material)


async def test_hooks_never_run(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", hooks=True)
    marker = tmp_path / "hook-ran"
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    write(repo, "a.txt", "one\n")
    base = commit_all(repo, "base")
    write(repo, "a.txt", "two\n")
    head = commit_all(repo, "head")
    marker.unlink(missing_ok=True)

    material = await rm.prepare(
        repo, target(base, head), job_id="job1", location=tmp_path / "loc"
    )

    assert not marker.exists(), "preparation ran a git hook"
    await rm.cleanup(repo, material)


async def test_files_modes_symlinks_gitlinks(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    write(repo, "a.txt", "one\n")
    base = commit_all(repo, "base")
    write(repo, "bin/run.sh", "#!/bin/sh\n")
    (repo / "bin" / "run.sh").chmod(0o755)
    (repo / "link").symlink_to("bin/run.sh")
    (repo / "raw.bin").write_bytes(b"\x00\xff\r\n\x80")
    git(repo, "add", "-A")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{base},sub")
    git(repo, "commit", "-q", "-m", "head")
    head = git(repo, "rev-parse", "HEAD").strip()

    material = await rm.prepare(
        repo, target(base, head), job_id="job1", location=tmp_path / "loc"
    )

    wt = material.worktree
    assert os.access(wt / "bin" / "run.sh", os.X_OK)
    assert not os.access(wt / "a.txt", os.X_OK)
    assert (wt / "link").is_symlink()
    assert os.readlink(wt / "link") == "bin/run.sh"
    assert (wt / "raw.bin").read_bytes() == b"\x00\xff\r\n\x80"
    assert (wt / "sub").is_dir() and list((wt / "sub").iterdir()) == []
    assert git(wt, "status", "--porcelain") == ""
    assert git(wt, "rev-parse", "HEAD").strip() == head
    await rm.cleanup(repo, material)


async def test_layout_and_registration_name(tmp_path: Path) -> None:
    repo, base, head = simple_repo(tmp_path)
    loc = tmp_path / "loc"

    material = await rm.prepare(repo, target(base, head), job_id="abc123", location=loc)

    assert material.registration == "cq-abc123"
    assert material.registration in registrations(repo)
    assert material.worktree.parent == material.artifact_dir.parent
    assert material.worktree.parent.parent == loc.resolve() or (
        material.worktree.parent.parent == loc
    )
    assert material.diff_path == material.artifact_dir / "review.diff"
    assert not material.artifact_dir.is_relative_to(material.worktree)
    assert git(material.worktree, "status", "--porcelain") == ""
    await rm.cleanup(repo, material)


async def test_gitmodules_and_lfs_pointer_are_not_refusals(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    write(repo, ".gitmodules", '[submodule "x"]\n\tpath = x\n\turl = ../x\n')
    write(
        repo,
        "big.bin",
        "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 3\n",
    )
    base = commit_all(repo, "base")
    write(repo, "a.txt", "unrelated\n")
    head = commit_all(repo, "head")

    material = await rm.prepare(
        repo, target(base, head), job_id="job1", location=tmp_path / "loc"
    )

    assert (material.worktree / ".gitmodules").is_file()
    assert "a.txt" in material.diff_path.read_text()
    await rm.cleanup(repo, material)


# ---- the diff artifact ----------------------------------------------------


async def test_two_dot_and_three_dot_differ_on_diverged_history(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path / "repo")
    write(repo, "root.txt", "r\n")
    root = commit_all(repo, "root")
    git(repo, "switch", "-q", "-c", "side")
    write(repo, "a.txt", "only on base\n")
    base = commit_all(repo, "base side")
    git(repo, "switch", "-q", "-c", "other", root)
    write(repo, "b.txt", "only on head\n")
    head = commit_all(repo, "head side")

    two = await rm.prepare(
        repo, target(base, head, "two_dot"), job_id="two", location=tmp_path / "loc"
    )
    three = await rm.prepare(
        repo, target(base, head, "three_dot"), job_id="three", location=tmp_path / "loc"
    )

    two_text = two.diff_path.read_text()
    three_text = three.diff_path.read_text()
    assert two_text != three_text
    assert two_text == git(repo, "diff", f"{base}..{head}")
    assert three_text == git(repo, "diff", f"{base}...{head}")
    assert "a.txt" in two_text and "a.txt" not in three_text
    await rm.cleanup(repo, two)
    await rm.cleanup(repo, three)


async def test_pr_diff_is_merge_base_form(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo")
    write(repo, "root.txt", "r\n")
    root = commit_all(repo, "root")
    write(repo, "main-only.txt", "m\n")
    base = commit_all(repo, "main moved")
    git(repo, "switch", "-q", "-c", "pr", root)
    write(repo, "pr.txt", "p\n")
    head = commit_all(repo, "pr")

    material = await rm.prepare(
        repo, target(base, head, "pr", pr_number=7), job_id="j", location=tmp_path / "l"
    )

    assert material.diff_path.read_text() == git(repo, "diff", f"{base}...{head}")
    await rm.cleanup(repo, material)


async def test_over_cap_diff_is_complete_with_delete_and_rename(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path / "repo")
    write(
        repo,
        "big.txt",
        "".join(f"old line {i:05d} padding padding\n" for i in range(3000)),
    )
    write(repo, "gone.txt", "".join(f"gone line {i}\n" for i in range(50)))
    write(repo, "old_name.txt", "".join(f"keep line {i}\n" for i in range(30)))
    base = commit_all(repo, "base")
    write(
        repo,
        "big.txt",
        "".join(f"new line {i:05d} padding padding\n" for i in range(3000)),
    )
    git(repo, "rm", "-q", "gone.txt")
    git(repo, "mv", "old_name.txt", "new_name.txt")
    head = commit_all(repo, "head")

    material = await rm.prepare(
        repo, target(base, head), job_id="j", location=tmp_path / "l"
    )

    data = material.diff_path.read_bytes()
    assert len(data) > 100_000
    assert data == git(repo, "diff", f"{base}...{head}").encode()
    text = data.decode()
    assert "deleted file mode" in text
    assert "-gone line 49" in text
    assert "rename from old_name.txt" in text
    await rm.cleanup(repo, material)


# ---- fetching -------------------------------------------------------------


def repo_with_remote_pr(tmp_path: Path) -> tuple[Path, Path, str, str]:
    """A user clone that lacks the PR head, and a bare remote that has it under
    refs/pull/7/head."""
    seed = init_repo(tmp_path / "seed")
    write(seed, "a.txt", "one\n")
    base = commit_all(seed, "base")
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    git(seed, "push", "-q", str(remote), "main")
    user = tmp_path / "user"
    git(tmp_path, "clone", "-q", str(remote), str(user))
    empty = tmp_path / "user-nohooks"
    empty.mkdir()
    git(user, "config", "core.hooksPath", str(empty))
    git(user, "remote", "remove", "origin")  # nothing may rely on origin
    write(seed, "a.txt", "one\ntwo\n")
    head = commit_all(seed, "pr head")
    git(seed, "push", "-q", str(remote), f"{head}:refs/pull/7/head")
    assert git(user, "cat-file", "-t", head, check=False) == ""
    return user, remote, base, head


async def test_fetch_uses_job_refs_and_leaves_user_state(tmp_path: Path) -> None:
    user, remote, base, head = repo_with_remote_pr(tmp_path)
    before = user_state(user)

    material = await rm.prepare(
        user,
        target(base, head, "pr", pr_number=7, fetch_url=str(remote)),
        job_id="j1",
        location=tmp_path / "l",
    )

    assert "refs/code-quorum/j1/head" in code_quorum_refs(user)
    assert (material.worktree / "a.txt").read_text() == "one\ntwo\n"
    assert user_state(user) == before
    await rm.cleanup(user, material)
    assert code_quorum_refs(user) == ""
    assert user_state(user) == before


async def test_two_concurrent_prepares_leave_no_refs(tmp_path: Path) -> None:
    user, remote, base, head = repo_with_remote_pr(tmp_path)
    before = user_state(user)
    tgt = target(base, head, "pr", pr_number=7, fetch_url=str(remote))

    first, second = await asyncio.gather(
        rm.prepare(user, tgt, job_id="ja", location=tmp_path / "l"),
        rm.prepare(user, tgt, job_id="jb", location=tmp_path / "l"),
    )

    assert first.worktree != second.worktree
    assert {first.registration, second.registration} <= set(registrations(user))
    await rm.cleanup(user, first)
    await rm.cleanup(user, second)
    assert code_quorum_refs(user) == ""
    assert registrations(user) == []
    assert user_state(user) == before


async def test_nothing_fetched_when_commits_present(tmp_path: Path) -> None:
    repo, base, head = simple_repo(tmp_path)

    material = await rm.prepare(
        repo,
        target(
            base, head, "pr", pr_number=7, fetch_url=str(tmp_path / "no-such-remote")
        ),
        job_id="j",
        location=tmp_path / "l",
    )

    assert code_quorum_refs(repo) == ""
    await rm.cleanup(repo, material)


async def test_missing_commit_without_fetch_url_is_refused(tmp_path: Path) -> None:
    repo, base, _head = simple_repo(tmp_path)

    with pytest.raises(rm.MaterialError, match="not available"):
        await rm.prepare(
            repo, target(base, "1" * 40), job_id="j", location=tmp_path / "l"
        )

    assert registrations(repo) == []


async def test_fetched_head_mismatch_is_refused_and_cleaned(tmp_path: Path) -> None:
    user, remote, base, head = repo_with_remote_pr(tmp_path)
    # The PR moved after the pin: the remote's pull/7/head is not the pinned sha.
    seed = tmp_path / "seed"
    write(seed, "a.txt", "moved\n")
    moved = commit_all(seed, "moved")
    git(seed, "push", "-q", "-f", str(remote), f"{moved}:refs/pull/7/head")
    git(seed, "push", "-q", str(remote), f"{head}:refs/heads/keep-old")

    with pytest.raises(rm.MaterialError, match="does not match"):
        await rm.prepare(
            user,
            target(base, head, "pr", pr_number=7, fetch_url=str(remote)),
            job_id="j",
            location=tmp_path / "l",
        )

    assert code_quorum_refs(user) == ""
    assert registrations(user) == []


# ---- cleanup and recovery -------------------------------------------------


async def test_cleanup_is_idempotent(tmp_path: Path) -> None:
    repo, base, head = simple_repo(tmp_path)
    material = await rm.prepare(
        repo, target(base, head), job_id="j", location=tmp_path / "l"
    )

    await rm.cleanup(repo, material)
    await rm.cleanup(repo, material)

    assert registrations(repo) == []
    assert not material.worktree.parent.exists()
    assert code_quorum_refs(repo) == ""


async def test_failed_prepare_leaves_nothing_and_cleanup_is_safe(
    tmp_path: Path,
) -> None:
    repo, base, head = simple_repo(tmp_path)
    loc = tmp_path / "l"
    blocked = loc / "j" / "cq-j"
    blocked.mkdir(parents=True)
    (blocked / "squatter").write_text("x")

    with pytest.raises(rm.MaterialError, match="already exists"):
        await rm.prepare(repo, target(base, head), job_id="j", location=loc)

    # A job directory prepare did not create is not its to delete.
    assert (blocked / "squatter").read_text() == "x"
    assert registrations(repo) == []
    assert code_quorum_refs(repo) == ""
    stub = rm.ReviewMaterial(
        worktree=blocked,
        artifact_dir=loc / "j" / "artifact",
        diff_path=loc / "j" / "artifact" / "review.diff",
        registration="cq-j",
        target=target(base, head),
    )
    await rm.cleanup(repo, stub)


async def test_reclaim_stale_after_directory_deleted_by_hand(tmp_path: Path) -> None:
    import shutil

    user, remote, base, head = repo_with_remote_pr(tmp_path)
    tgt = target(base, head, "pr", pr_number=7, fetch_url=str(remote))
    gone = await rm.prepare(user, tgt, job_id="gone", location=tmp_path / "l")
    fresh = await rm.prepare(user, tgt, job_id="fresh", location=tmp_path / "l")
    git(user, "worktree", "add", "-q", "--detach", str(tmp_path / "mine"), base)
    assert "refs/code-quorum/gone/head" in code_quorum_refs(user)
    shutil.rmtree(gone.worktree.parent)

    reclaimed = await rm.reclaim_stale(user, lease_seconds=3600)

    assert reclaimed == ["cq-gone"]
    assert "cq-gone" not in registrations(user)
    assert "refs/code-quorum/gone/" not in code_quorum_refs(user)
    assert "cq-fresh" in registrations(user)  # a fresh lease is not reclaimed
    assert "mine" in registrations(user)  # a user worktree is never touched
    assert fresh.worktree.is_dir()
    await rm.cleanup(user, fresh)


async def test_reclaim_stale_never_removes_a_user_worktree_named_cq(
    tmp_path: Path,
) -> None:
    # q-review f212486c: a user worktree whose directory is named cq-* has a
    # cq-* registration but no lease; age alone must not make it ours.
    repo, base, _ = simple_repo(tmp_path)
    git(repo, "worktree", "add", "-q", "--detach", str(tmp_path / "cq-mine"), base)
    reg = repo / ".git" / "worktrees" / "cq-mine"
    ancient = time.time() - 10_000
    os.utime(reg, (ancient, ancient))

    assert await rm.reclaim_stale(repo, lease_seconds=3600) == []
    assert "cq-mine" in registrations(repo)


async def test_reclaim_stale_by_expired_lease_and_touch_lease(tmp_path: Path) -> None:
    repo, base, head = simple_repo(tmp_path)
    material = await rm.prepare(
        repo, target(base, head), job_id="old", location=tmp_path / "l"
    )
    lease = repo / ".git" / "worktrees" / "cq-old" / "cq-lease.json"
    assert json.loads(lease.read_text())["job_id"] == "old"
    ancient = time.time() - 10_000
    os.utime(lease, (ancient, ancient))

    rm.touch_lease(repo, material.registration)
    assert lease.stat().st_mtime > ancient + 5_000
    assert await rm.reclaim_stale(repo, lease_seconds=3600) == []

    os.utime(lease, (ancient, ancient))
    assert await rm.reclaim_stale(repo, lease_seconds=3600) == ["cq-old"]
    assert registrations(repo) == []
    assert not material.worktree.parent.exists()


async def test_prepare_refuses_colliding_registration_without_deleting_it(
    tmp_path: Path,
) -> None:
    repo, base, head = simple_repo(tmp_path)
    existing = tmp_path / "other" / "cq-collide"
    git(repo, "worktree", "add", "-q", "--detach", str(existing), base)
    assert registrations(repo) == ["cq-collide"]

    with pytest.raises(rm.MaterialError, match="already exists"):
        await rm.prepare(
            repo,
            target(base, head),
            job_id="collide",
            location=tmp_path / "prepared",
        )

    assert registrations(repo) == ["cq-collide"]
    assert existing.is_dir()
    assert not (tmp_path / "prepared" / "collide").exists()


# ---- pinning --------------------------------------------------------------


async def test_pin_range_peels_tags_and_keeps_kind(tmp_path: Path) -> None:
    repo, base, head = simple_repo(tmp_path)
    git(repo, "tag", "-a", "-m", "annotated", "v1", base)

    three = await rm.pin_range(repo, f"v1...{head[:12]}")
    two = await rm.pin_range(repo, "v1..main")

    assert (three.kind, three.base, three.head) == ("three_dot", base, head)
    assert (two.kind, two.base, two.head) == ("two_dot", base, head)


async def test_pin_range_refuses_unresolvable(tmp_path: Path) -> None:
    repo, _base, _head = simple_repo(tmp_path)

    with pytest.raises(rm.MaterialError):
        await rm.pin_range(repo, "nope..main")
    with pytest.raises(rm.MaterialError):
        await rm.pin_range(repo, "main")
