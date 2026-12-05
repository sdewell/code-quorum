"""The reviewed material every seat reads: a detached linked worktree at the
pinned head commit plus the complete diff, built without running a git hook or
filter and without moving the user's branches, index, checkout, or FETCH_HEAD.

The reviewed content is untrusted. Nothing here runs a command because of what
a commit contains: every git call carries an empty hooks directory and blanked
filter drivers, files come from raw blobs (never a checkout or `git archive`,
both of which run smudge filters), and the diff runs with no external diff and
no textconv. See docs/plans/2026-11-15-review-reads-reviewed-head.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

from quorum.context import _kill_and_reap

GIT_TIMEOUT_S = 120.0
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_REGISTRATION_RE = re.compile(r"^cq-[A-Za-z0-9_-]{1,64}$")
_LEASE_NAME = "cq-lease.json"
_FILTER_KEY_PATTERN = r"^filter\..*\.(clean|smudge|process)$"
_COPY_CHUNK = 1 << 20
_AGED_S = 60.0


class MaterialError(ValueError):
    """The reviewed material cannot be built; the message names the cause."""


@dataclass(frozen=True)
class PinnedTarget:
    kind: Literal["pr", "two_dot", "three_dot"]
    base: str  # full commit sha
    head: str  # full commit sha
    pr_number: int | None = None
    fetch_url: str | None = None  # where to fetch missing commits (PR only)


@dataclass(frozen=True)
class ReviewMaterial:
    worktree: Path  # seats' cwd: detached linked worktree at head
    artifact_dir: Path  # job-private dir beside the worktree, not inside it
    diff_path: Path  # artifact_dir / "review.diff": the complete diff
    registration: str  # worktree registration name, "cq-<job_id>"
    target: PinnedTarget


@dataclass(frozen=True)
class _Out:
    rc: int
    out: bytes
    err: str


def _git_env() -> dict[str, str]:
    # GIT_DIR, GIT_WORK_TREE, GIT_COMMON_DIR and friends override `-C`
    # discovery, so none of git's own environment is inherited.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git_argv(
    hooks: Path, filters: tuple[str, ...], args: tuple[str, ...]
) -> list[str]:
    overrides = [
        f"core.hooksPath={hooks}",
        "core.fsmonitor=false",
        "submodule.recurse=false",
        *(f"{key}=" for key in filters),
    ]
    argv = ["git"]
    for item in overrides:
        argv += ["-c", item]
    return [*argv, *args]


async def _git(
    cwd: Path,
    *args: str,
    hooks: Path,
    filters: tuple[str, ...] = (),
    stdout: IO[bytes] | None = None,
    timeout: float = GIT_TIMEOUT_S,
) -> _Out:
    try:
        proc = await asyncio.create_subprocess_exec(
            *_git_argv(hooks, filters, args),
            cwd=str(cwd),
            env=_git_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=stdout if stdout is not None else asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise MaterialError(f"cannot run git: {exc}") from exc
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        await _kill_and_reap(proc)
        raise MaterialError(f"git {args[0]} timed out after {timeout:.0f}s") from None
    except asyncio.CancelledError:
        await _kill_and_reap(proc)
        raise
    return _Out(
        proc.returncode or 0,
        out or b"",
        err.decode("utf-8", errors="replace").strip(),
    )


async def _git_ok(
    cwd: Path,
    *args: str,
    what: str,
    hooks: Path,
    filters: tuple[str, ...] = (),
    timeout: float = GIT_TIMEOUT_S,
) -> bytes:
    res = await _git(cwd, *args, hooks=hooks, filters=filters, timeout=timeout)
    if res.rc != 0:
        raise MaterialError(f"{what}: {res.err or f'git exited {res.rc}'}")
    return res.out


async def _common_dir(repo: Path, hooks: Path) -> Path:
    out = await _git_ok(
        repo,
        "rev-parse",
        "--path-format=absolute",
        "--git-common-dir",
        what=f"{repo} is not a git repository",
        hooks=hooks,
    )
    return Path(out.decode().strip())


async def _filter_keys(repo: Path, hooks: Path) -> tuple[str, ...]:
    res = await _git(
        repo,
        "config",
        "--name-only",
        "-z",
        "--get-regexp",
        _FILTER_KEY_PATTERN,
        hooks=hooks,
    )
    if res.rc == 1:  # no match: no filter drivers configured
        return ()
    if res.rc != 0:
        raise MaterialError(f"cannot list git filter drivers: {res.err}")
    keys = [k for k in res.out.decode("utf-8", errors="replace").split("\0") if k]
    # A driver marked `required` (git-lfs does) makes a blanked command a hard
    # error instead of a no-op, so its `required` flag is blanked with it.
    keys += [f"{k.rsplit('.', 1)[0]}.required" for k in keys]
    return tuple(dict.fromkeys(keys))


async def _has_commit(repo: Path, sha: str, hooks: Path) -> bool:
    res = await _git(repo, "cat-file", "-e", f"{sha}^{{commit}}", hooks=hooks)
    return res.rc == 0


async def pin_range(repo: Path, spec: str) -> PinnedTarget:
    """Pin `A..B` or `A...B` to commit shas (annotated tags peeled)."""
    if "..." in spec:
        kind: Literal["two_dot", "three_dot"] = "three_dot"
        left, right = spec.split("...", 1)
    elif ".." in spec:
        kind = "two_dot"
        left, right = spec.split("..", 1)
    else:
        raise MaterialError(f"not a range: {spec!r}")
    shas = []
    with tempfile.TemporaryDirectory(prefix="review-material-hooks-") as hooks:
        for ref in (left, right):
            if not ref or ref.startswith("-"):
                raise MaterialError(f"unusable range side {ref!r} in {spec!r}")
            res = await _git(
                Path(repo),
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{ref}^{{commit}}",
                hooks=Path(hooks),
            )
            if res.rc != 0:
                raise MaterialError(f"cannot resolve {ref!r} to a commit in {spec!r}")
            shas.append(res.out.decode().strip())
    return PinnedTarget(kind=kind, base=shas[0], head=shas[1])


async def _ensure_commits(
    repo: Path, target: PinnedTarget, job_id: str, hooks: Path
) -> None:
    missing_head = not await _has_commit(repo, target.head, hooks)
    missing_base = not await _has_commit(repo, target.base, hooks)
    if not (missing_head or missing_base):
        return  # nothing to fetch, no network needed
    if target.kind != "pr" or target.pr_number is None or not target.fetch_url:
        gone = target.head if missing_head else target.base
        raise MaterialError(
            f"commit {gone[:12]} is not available locally and cannot be fetched"
        )
    prefix = f"refs/code-quorum/{job_id}"
    specs = []
    if missing_head:
        specs.append(f"+refs/pull/{target.pr_number}/head:{prefix}/head")
    if missing_base:
        specs.append(f"+{target.base}:{prefix}/base")
    await _git_ok(
        repo,
        "fetch",
        "--quiet",
        "--no-write-fetch-head",
        "--no-tags",
        "--no-prune",
        "--no-recurse-submodules",
        "--no-auto-gc",
        "--",
        target.fetch_url,
        *specs,
        what="fetch failed",
        hooks=hooks,
    )
    if missing_head:
        res = await _git(
            repo, "rev-parse", "--verify", f"{prefix}/head^{{commit}}", hooks=hooks
        )
        fetched = res.out.decode().strip()
        if res.rc != 0 or fetched != target.head:
            raise MaterialError(
                f"fetched PR head {fetched[:12] or 'nothing'} does not match "
                f"pinned head {target.head[:12]}"
            )
    for sha in (target.head, target.base):
        if not await _has_commit(repo, sha, hooks):
            raise MaterialError(f"commit {sha[:12]} is still missing after fetch")


def _safe_parts(raw: bytes) -> tuple[str, ...]:
    parts = tuple(os.fsdecode(p) for p in raw.split(b"/"))
    if any(p in ("", ".", "..") or p.lower() == ".git" for p in parts):
        raise MaterialError(f"unsafe path in the reviewed tree: {os.fsdecode(raw)!r}")
    return parts


async def _read_blob(
    proc: asyncio.subprocess.Process, sha: str, sink: IO[bytes] | None
) -> bytes:
    """One `cat-file --batch` round trip. Bytes go to `sink`, or come back
    when `sink` is None."""
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"{sha}\n".encode())
    await proc.stdin.drain()
    header = (await proc.stdout.readline()).split()
    if len(header) != 3 or header[1] != b"blob":
        raise MaterialError(f"blob {sha[:12]} cannot be read")
    left = int(header[2])
    collected = bytearray()
    while left:
        chunk = await proc.stdout.read(min(left, _COPY_CHUNK))
        if not chunk:
            raise MaterialError(f"blob {sha[:12]} ended early")
        left -= len(chunk)
        if sink is None:
            collected += chunk
        else:
            sink.write(chunk)
    await proc.stdout.readexactly(1)  # the newline git adds after each object
    return bytes(collected)


async def _fill_worktree(repo: Path, worktree: Path, head: str, hooks: Path) -> None:
    listing = await _git_ok(
        repo,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        head,
        what="cannot list the reviewed tree",
        hooks=hooks,
    )
    files: list[tuple[tuple[str, ...], str, bool]] = []
    links: list[tuple[tuple[str, ...], str]] = []
    gitlinks: list[tuple[str, ...]] = []
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        meta, _, raw_path = entry.partition(b"\t")
        mode, kind, sha = meta.decode().split(" ")
        parts = _safe_parts(raw_path)
        if kind == "commit":  # gitlink: leave an empty directory
            gitlinks.append(parts)
        elif mode == "120000":
            links.append((parts, sha))
        else:
            files.append((parts, sha, mode == "100755"))

    proc = await asyncio.create_subprocess_exec(
        *_git_argv(hooks, (), ("cat-file", "--batch")),
        cwd=str(repo),
        env=_git_env(),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        # Regular files first, symlinks last: no symlink exists while files
        # are written, so a hostile tree cannot route a write through one.
        for parts, sha, executable in files:
            dest = worktree.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "xb") as fh:
                await _read_blob(proc, sha, fh)
            os.chmod(dest, 0o755 if executable else 0o644)
        for parts, sha in links:
            dest = worktree.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            link_target = await _read_blob(proc, sha, None)
            os.symlink(os.fsdecode(link_target), dest)
        for parts in gitlinks:
            worktree.joinpath(*parts).mkdir(parents=True, exist_ok=True)
        # Git's racy-timestamp rule: an entry whose mtime is not older than the
        # index file's gets re-read through the clean filter by every later
        # `git status`, which would run the user's filter on reviewed content.
        # Dating the files into the past makes the refreshed stat data trusted.
        aged = time.time() - _AGED_S
        for parts, _sha, _exe in files:
            os.utime(worktree.joinpath(*parts), (aged, aged))
        for parts, _sha in links:
            os.utime(worktree.joinpath(*parts), (aged, aged), follow_symlinks=False)
        assert proc.stdin is not None
        proc.stdin.close()
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except BaseException:
        await _kill_and_reap(proc)
        raise


async def _write_diff(
    repo: Path, target: PinnedTarget, diff_path: Path, hooks: Path
) -> None:
    if target.kind == "two_dot":
        left = target.base
    else:
        res = await _git(repo, "merge-base", target.base, target.head, hooks=hooks)
        left = res.out.decode().strip()
        if res.rc != 0 or not left:
            raise MaterialError(
                f"no merge base between {target.base[:12]} and {target.head[:12]}"
            )
    with open(diff_path, "wb") as fh:
        res = await _git(
            repo,
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            left,
            target.head,
            hooks=hooks,
            stdout=fh,
        )
    if res.rc != 0:
        raise MaterialError(f"git diff failed: {res.err}")


def _lease_path(common: Path, registration: str) -> Path:
    return common / "worktrees" / registration / _LEASE_NAME


async def prepare(
    repo: Path, target: PinnedTarget, *, job_id: str, location: Path
) -> ReviewMaterial:
    """Build the reviewed material for `target` under `location`/<job_id>/:
    `cq-<job_id>/` (the worktree) and `artifact/` (the diff) as siblings.

    The worktree directory is named `cq-<job_id>` because git names a
    worktree's registration after its directory's basename."""
    if not _JOB_ID_RE.match(job_id):
        raise MaterialError(f"unusable job id {job_id!r}")
    repo = Path(repo).resolve()
    root = Path(location).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    job_dir = root.resolve() / job_id
    registration = f"cq-{job_id}"
    material = ReviewMaterial(
        worktree=job_dir / registration,
        artifact_dir=job_dir / "artifact",
        diff_path=job_dir / "artifact" / "review.diff",
        registration=registration,
        target=target,
    )
    hooks = job_dir / "empty-hooks"
    # Exclusive create: only a directory this call made is ours, so cleanup
    # on failure is armed only after this succeeds.
    try:
        job_dir.mkdir()
    except FileExistsError as exc:
        raise MaterialError(f"job directory already exists: {job_dir}") from exc
    except OSError as exc:
        raise MaterialError(f"cannot create the job directory: {exc}") from exc
    try:
        material.artifact_dir.mkdir()
        hooks.mkdir(exist_ok=True)
        common = await _common_dir(repo, hooks)
        if (common / "worktrees" / registration).exists():
            raise MaterialError(f"worktree registration already exists: {registration}")
        filters = await _filter_keys(repo, hooks)
        await _ensure_commits(repo, target, job_id, hooks)
        await _git_ok(
            repo,
            "worktree",
            "add",
            "--no-checkout",
            "--detach",
            str(material.worktree),
            target.head,
            what="worktree add failed",
            hooks=hooks,
        )
        git_dir = await _git_ok(
            material.worktree,
            "rev-parse",
            "--absolute-git-dir",
            what="worktree add failed",
            hooks=hooks,
        )
        registered = Path(git_dir.decode().strip()).name
        if registered != registration:
            raise MaterialError(
                f"worktree add failed: git registered {registered}, "
                f"expected {registration}"
            )
        _lease_path(common, registration).write_text(
            json.dumps(
                {"job_id": job_id, "created": time.time(), "job_dir": str(job_dir)}
            )
        )
        await _fill_worktree(repo, material.worktree, target.head, hooks)
        await _git_ok(
            material.worktree,
            "read-tree",
            target.head,
            what="cannot build the index",
            hooks=hooks,
            filters=filters,
        )
        await _git_ok(
            material.worktree,
            "update-index",
            "-q",
            "--refresh",
            what="cannot refresh the index",
            hooks=hooks,
            filters=filters,
        )
        await _write_diff(repo, target, material.diff_path, hooks)
    except BaseException as exc:
        await asyncio.shield(cleanup(repo, material))
        if isinstance(exc, OSError):
            raise MaterialError(f"cannot build the reviewed material: {exc}") from exc
        raise
    return material


def _rmtree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


async def _delete_job_refs(repo: Path, job_id: str, hooks: Path) -> None:
    res = await _git(
        repo,
        "for-each-ref",
        "--format=%(refname)",
        f"refs/code-quorum/{job_id}/",
        hooks=hooks,
    )
    if res.rc != 0:
        return
    for ref in res.out.decode().split():
        await _git(repo, "update-ref", "-d", ref, hooks=hooks)


async def _remove_job(
    repo: Path,
    common: Path | None,
    registration: str,
    job_dir: Path | None,
    hooks: Path,
    *,
    expected_worktree: Path | None = None,
) -> None:
    if job_dir is not None:
        _rmtree(job_dir)
    if common is not None and _REGISTRATION_RE.match(registration):
        reg_dir = common / "worktrees" / registration
        if reg_dir.exists() and expected_worktree is not None:
            registered = _registered_worktree(reg_dir)
            if (
                registered is not None
                and registered.resolve() != expected_worktree.resolve()
            ):
                # Registration belongs to another worktree; never remove it or
                # its refs when our own prepare() collided on the name.
                return
        _rmtree(reg_dir)
        await _delete_job_refs(repo, registration[3:], hooks)


async def cleanup(repo: Path, material: ReviewMaterial) -> None:
    """Remove the worktree, its registration, the job directory, and the
    per-job refs. Idempotent, and safe after a prepare that failed midway;
    best effort, so it never raises (reclaim_stale picks up what it misses)."""
    repo = Path(repo).resolve()
    job_dir = material.worktree.parent
    # Only a directory named for the job is ours to delete whole.
    owned = job_dir.name == material.registration[3:]
    with tempfile.TemporaryDirectory(prefix="review-material-hooks-") as hooks_dir:
        hooks = Path(hooks_dir)
        try:
            common = await _common_dir(repo, hooks)
        except MaterialError:
            common = None
        if not owned:
            _rmtree(material.worktree)
            _rmtree(material.artifact_dir)
        await _remove_job(
            repo,
            common,
            material.registration,
            job_dir if owned else None,
            hooks,
            expected_worktree=material.worktree,
        )


def _common_dir_sync(repo: Path) -> Path | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(proc.stdout.strip()) if proc.returncode == 0 else None


def touch_lease(repo: Path, registration: str) -> None:
    """Refresh the lease's mtime; a missing lease or repository is ignored."""
    if not _REGISTRATION_RE.match(registration):
        return
    common = _common_dir_sync(Path(repo))
    if common is None:
        return
    try:
        os.utime(_lease_path(common, registration))
    except OSError:
        pass


def _registered_worktree(reg_dir: Path) -> Path | None:
    try:
        gitdir = (reg_dir / "gitdir").read_text().strip()
    except OSError:
        return None
    return Path(gitdir).parent if gitdir else None


def _job_dir_of_registration(reg_dir: Path) -> Path | None:
    """The job directory recorded in the lease, or the worktree's parent;
    None unless it is named for the job."""
    candidates = []
    try:
        lease = json.loads((reg_dir / _LEASE_NAME).read_text())
        candidates.append(Path(lease["job_dir"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    worktree = _registered_worktree(reg_dir)
    if worktree is not None:
        candidates.append(worktree.parent)
    return next((c for c in candidates if c.name == reg_dir.name[3:]), None)


async def reclaim_stale(
    repo: Path, *, lease_seconds: float, now: float | None = None
) -> list[str]:
    """Remove `cq-*` registrations whose lease is older than `lease_seconds`
    or whose worktree directory is gone, with their job directory and refs.
    Returns the registrations removed. Other worktrees are never touched."""
    repo = Path(repo).resolve()
    clock = time.time() if now is None else now
    removed: list[str] = []
    with tempfile.TemporaryDirectory(prefix="review-material-hooks-") as hooks_dir:
        hooks = Path(hooks_dir)
        common = await _common_dir(repo, hooks)
        worktrees = common / "worktrees"
        if not worktrees.is_dir():
            return removed
        for reg_dir in sorted(worktrees.glob("cq-*")):
            if not (reg_dir.is_dir() and _REGISTRATION_RE.match(reg_dir.name)):
                continue
            try:
                mtime = (reg_dir / _LEASE_NAME).stat().st_mtime
            except OSError:
                # No lease: a user's own worktree named cq-*, or a job between
                # `worktree add` and the lease write. Never ours to remove.
                continue
            worktree = _registered_worktree(reg_dir)
            gone = worktree is not None and not worktree.exists()
            if not (gone or clock - mtime > lease_seconds):
                continue
            await _remove_job(
                repo, common, reg_dir.name, _job_dir_of_registration(reg_dir), hooks
            )
            removed.append(reg_dir.name)
    return removed
