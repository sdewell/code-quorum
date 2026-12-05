"""Pin explicit review targets and keep their material alive for every round."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quorum import review_material as material
from quorum.agents import Agent, AgentResult
from quorum.agents.base import communicate_or_kill
from quorum.agents.gemini_cli import GeminiCliAgent
from quorum.agents.opencode import OpenCodeAgent
from quorum.agents.seat_helper import SeatHelperAgent
from quorum.orchestration import (
    NO_SCOPE_NOTICE,
    REVIEW_DIFF_MAX_BYTES,
    REVIEW_PROMPT,
    run_mode,
)

_METADATA_TIMEOUT_S = 30.0
_PR_SHORT = re.compile(r"^pr:([1-9][0-9]*)$")
_PR_URL = re.compile(
    r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)/?$"
)
_REPO_URL = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$")
_COMMIT = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


@dataclass(frozen=True)
class ReviewTarget:
    pinned: material.PinnedTarget
    subject: str


def _metadata_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_") and key != "GH_REPO"
    }


async def _metadata(cwd: Path, *args: str) -> dict[str, Any]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            env=_metadata_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise material.MaterialError(
            f"cannot read GitHub review metadata: {exc}"
        ) from exc
    try:
        stdout, stderr = await asyncio.wait_for(
            communicate_or_kill(proc, pgid=proc.pid), _METADATA_TIMEOUT_S
        )
    except TimeoutError:
        raise material.MaterialError(
            "GitHub review metadata request timed out"
        ) from None
    if proc.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise material.MaterialError(f"cannot read GitHub review metadata: {detail}")
    try:
        value = json.loads(stdout)
    except (ValueError, UnicodeError) as exc:
        raise material.MaterialError(
            "GitHub review metadata is not valid JSON"
        ) from exc
    if not isinstance(value, dict):
        raise material.MaterialError("GitHub review metadata is not an object")
    return value


def _commit(value: object, field: str) -> str:
    if not isinstance(value, str) or not _COMMIT.fullmatch(value):
        raise material.MaterialError(f"GitHub review metadata has no valid {field}")
    return value.lower()


async def pin_review_target(target: str | None, cwd: Path) -> ReviewTarget | None:
    """Pin PR/range metadata; leave working-tree targets to the existing resolver."""
    spec = (target or "").strip()
    short, url = _PR_SHORT.fullmatch(spec), _PR_URL.fullmatch(spec)
    if short is not None or url is not None:
        if short is not None:
            number = int(short[1])
        else:
            assert url is not None
            number = int(url[3])
        pr = spec if url is not None else str(number)
        metadata = await _metadata(
            cwd,
            "gh",
            "pr",
            "view",
            pr,
            "--json",
            "title,body,baseRefOid,headRefOid,url",
        )
        canonical = metadata.get("url")
        canonical_pr = (
            _PR_URL.fullmatch(canonical) if isinstance(canonical, str) else None
        )
        if canonical_pr is None or int(canonical_pr[3]) != number:
            raise material.MaterialError(
                "GitHub review metadata has no matching PR URL"
            )
        repo = await _metadata(cwd, "gh", "repo", "view", "--json", "url")
        repo_url = repo.get("url")
        current = _REPO_URL.fullmatch(repo_url) if isinstance(repo_url, str) else None
        identity = (canonical_pr[1].lower(), canonical_pr[2].lower())
        if current is None or (current[1].lower(), current[2].lower()) != identity:
            raise material.MaterialError(
                f"PR repository {canonical_pr[1]}/{canonical_pr[2]} "
                "does not match cwd; "
                "cross-repository review is not supported"
            )
        title, body = metadata.get("title"), metadata.get("body")
        if not isinstance(title, str) or not isinstance(body, str):
            raise material.MaterialError(
                "GitHub review metadata has no title/body text"
            )
        pinned = material.PinnedTarget(
            kind="pr",
            base=_commit(metadata.get("baseRefOid"), "baseRefOid"),
            head=_commit(metadata.get("headRefOid"), "headRefOid"),
            pr_number=number,
            fetch_url=f"https://github.com/{canonical_pr[1]}/{canonical_pr[2]}.git",
        )
        return ReviewTarget(pinned=pinned, subject=f"{title}\n\n{body}".strip())
    if not spec.startswith("-") and ".." in spec:
        return ReviewTarget(
            pinned=await material.pin_range(cwd, spec), subject=f"range review {spec}"
        )
    return None


LEASE_SECONDS = 30 * 60.0
LEASE_REFRESH_SECONDS = 30.0


async def _refresh_lease(repo: Path, registration: str) -> None:
    while True:
        await asyncio.to_thread(material.touch_lease, repo, registration)
        await asyncio.sleep(LEASE_REFRESH_SECONDS)


def _agents_with_artifact(agents: list[Agent], artifact_dir: Path) -> list[Agent]:
    bound = []
    for agent in agents:
        candidate = copy.copy(agent)
        if isinstance(candidate, GeminiCliAgent) or (
            isinstance(candidate, SeatHelperAgent) and candidate.name == "gemini"
        ):
            existing = tuple(getattr(candidate, "extra_read_dirs", ()))
            candidate.extra_read_dirs = (*existing, str(artifact_dir))
        if isinstance(candidate, OpenCodeAgent):
            existing_files = tuple(getattr(candidate, "extra_read_files", ()))
            candidate.extra_read_files = (
                *existing_files,
                str(artifact_dir / "review.diff"),
            )
        bound.append(candidate)
    return bound


def _review_diff(prepared: material.ReviewMaterial) -> str:
    header = (
        "[PINNED REVIEW MATERIAL]\n"
        f"Reviewed head: {prepared.target.head}\n"
        f"Reviewed files: {prepared.worktree}\n"
        f"Full diff artifact: {prepared.diff_path}\n"
    )
    if prepared.diff_path.stat().st_size > REVIEW_DIFF_MAX_BYTES:
        return header + (
            "The files and diff are from the same pinned commits. Read the "
            "artifact for the exact change, including deletions and renamed "
            "paths.\n\n"
            "[DIFF TOO LARGE — TRUNCATED]\n"
            f"The full diff exceeds {REVIEW_DIFF_MAX_BYTES} bytes. "
            "Open the full diff artifact named above; no patch lines are omitted "
            "from that file.\n"
        )
    return (
        header + "The files and diff are from the same pinned commits. The complete "
        "diff is inlined below (also saved at the artifact path above).\n\n"
        + prepared.diff_path.read_text(encoding="utf-8", errors="replace")
    )


async def run_pinned_review(
    request: ReviewTarget,
    *,
    cwd: Path,
    agents: list[Agent],
    scope_text: str,
    location: Path | None = None,
    job_id: str | None = None,
    **run_mode_kwargs: Any,
) -> list[list[AgentResult]] | None:
    """Own prepared files through every round; return None for an empty diff."""
    repo = cwd.resolve()
    parent = location or Path(tempfile.gettempdir()) / "code-quorum-reviews"
    review_job_id = job_id if job_id is not None else uuid.uuid4().hex
    await material.reclaim_stale(repo, lease_seconds=LEASE_SECONDS)
    prepared = None
    heartbeat = asyncio.create_task(_refresh_lease(repo, f"cq-{review_job_id}"))
    try:
        prepared = await material.prepare(
            repo, request.pinned, job_id=review_job_id, location=parent
        )
        if prepared.diff_path.stat().st_size == 0:
            return None
        return await run_mode(
            prompt=REVIEW_PROMPT.format(
                diff=_review_diff(prepared), scope=scope_text or NO_SCOPE_NOTICE
            ),
            cwd=prepared.worktree,
            context_cwd=repo,
            agents=_agents_with_artifact(agents, prepared.artifact_dir),
            context_subject=request.subject,
            phase="review",
            **run_mode_kwargs,
        )
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
        if prepared is not None:
            await asyncio.shield(material.cleanup(repo, prepared))
