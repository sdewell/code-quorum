from __future__ import annotations

import asyncio
import contextlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import __version__
from .base import (
    UNAVAILABLE_REASONS,
    Agent,
    AgentResult,
    _atomic_write_json,
    _ensure_private_dir,
)
from .claude import DEFAULT_EFFORT as CLAUDE_DEFAULT_EFFORT
from .claude import DEFAULT_MODEL as CLAUDE_DEFAULT_MODEL
from .claude import VALID_EFFORTS as CLAUDE_VALID_EFFORTS
from .claude import ClaudeAgent
from .gemini_cli import (
    AGY_STARTUP_CRASH_WINDOW_S,
    AGY_STARTUP_RETRY_DELAY_S,
    GEMINI_CLI_PRINT_TIMEOUT_S,
    GEMINI_CLI_TIMEOUT_GRACE_S,
    GeminiCliAgent,
)
from .gemini_cli import DEFAULT_MODEL as GEMINI_DEFAULT_MODEL

HELPER_UNAVAILABLE_RC = 5
HELPER_TIMEOUT_RC = 124
HELPER_LABEL = "com.code-quorum.seat-helper"
HELPER_PROTOCOL_VERSION = 3
CODEX_PLUGIN_CACHE = Path("~/.codex/plugins/cache").expanduser()
RESULT_TTL_S = 300.0
# Cap on a request's timeout_s. Mirrors quorum.council.AGENT_TIMEOUT_S, which
# cannot be imported here (council imports quorum.agents, so it would cycle);
# a test pins the two together.
HELPER_MAX_TIMEOUT_S = 900.0
# The Gemini seat's own print-timeout, so a review gets one budget whichever
# host runs it (gemini_cli.GEMINI_CLI_PRINT_TIMEOUT_S explains the number).
_HELPER_DEFAULT_TIMEOUT_S = GEMINI_CLI_PRINT_TIMEOUT_S
# Requests the helper runs at once; further claimed requests wait their turn.
HELPER_MAX_INFLIGHT = 8
# Client slack past the helper's own deadline before it gives up on a result.
_HELPER_CLIENT_MARGIN_S = 30.0
_ROOT_NAME = f"code-quorum-seat-helper-{os.getuid()}"
_ALLOWED_ROOTS_ENV = "CODE_QUORUM_HELPER_ALLOWED_ROOTS"
_REQUEST_ID_CHARS = frozenset("0123456789abcdef")
_SUPPORTED_SEATS = frozenset({"claude", "gemini"})
_HEARTBEAT_INTERVAL_S = 1.0
_HEARTBEAT_MAX_AGE_S = 5.0


def default_spool_dir() -> Path:
    return Path("/tmp") / _ROOT_NAME


def default_launchagent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{HELPER_LABEL}.plist"


def default_log_dir() -> Path:
    return Path.home() / "Library" / "Logs"


def _package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_project_root(cwd: Path | None = None) -> Path:
    candidate = (cwd or Path.cwd()).resolve()
    if (candidate / "pyproject.toml").is_file() and (candidate / "quorum").is_dir():
        return candidate
    return _package_root()


def default_allowed_roots() -> tuple[Path, ...]:
    raw = os.environ.get(_ALLOWED_ROOTS_ENV, "").strip()
    if raw:
        return tuple(
            Path(part).expanduser().resolve()
            for part in raw.split(os.pathsep)
            if part.strip()
        )
    home = Path.home()
    return (
        (home / "Code").resolve(),
        (home / "src").resolve(),
        (home / ".codex" / "agent-worktrees").resolve(),
    )


def legacy_default_allowed_roots() -> tuple[Path, ...]:
    """The two-root default set before ~/.codex/agent-worktrees was added.

    A helper installed under those old defaults reports live roots of
    exactly this pair; ``update-codex`` uses this to detect "still on
    defaults" and avoid freezing it in place -- see
    ``codex_update.perform_codex_update``.
    """
    home = Path.home()
    return ((home / "Code").resolve(), (home / "src").resolve())


def _allowed_roots_env(roots: tuple[Path, ...]) -> str:
    return os.pathsep.join(str(root) for root in roots)


def _path_env(uv_binary: Path, seat_binaries: tuple[Path, ...]) -> str:
    candidates = [str(uv_binary.parent), *(str(path.parent) for path in seat_binaries)]
    candidates.extend(os.environ.get("PATH", "").split(os.pathsep))
    return os.pathsep.join(dict.fromkeys(part for part in candidates if part))


def _under_any(path: Path, roots: tuple[Path, ...]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
        except ValueError:
            continue
        return True
    return False


def _git_binary() -> str | None:
    # The helper's launchd PATH is assembled at install time; /usr/bin/git is
    # the one location macOS guarantees when the user's PATH lacks git.
    found = shutil.which("git")
    if found:
        return found
    fallback = Path("/usr/bin/git")
    return str(fallback) if fallback.is_file() else None


_GIT_QUERY_TIMEOUT_S = 10


def _git_query_env() -> dict[str, str]:
    # GIT_DIR, GIT_WORK_TREE and GIT_COMMON_DIR override `git -C <path>`
    # discovery: an exported GIT_DIR naming an allowed repository would make
    # every directory look like one of its worktrees. The query sees none of
    # git's environment.
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


def _git_query(git: str, path: Path, *args: str) -> str | None:
    """stdout of `git -C <path> <args>`, or None on any failure."""
    try:
        proc = subprocess.run(
            [git, "-C", str(path), *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_GIT_QUERY_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
            env=_git_query_env(),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def linked_worktree_repo(path: Path) -> Path | None:
    """The git directory of the repository that the linked worktree at `path`
    belongs to (resolved), or None when `path` is not a linked worktree: a
    main checkout or any directory inside it, a bare repository, no
    repository, or no git.

    A linked worktree is one whose `--git-dir` (its slot under
    `<common>/worktrees/`) differs from its `--git-common-dir`. The common
    directory is the repository: for an ordinary checkout it is `<checkout>/.git`,
    and for a `--separate-git-dir` checkout it is wherever that flag put it. Git
    records no checkout path for the latter (`git worktree list` names the git
    directory's parent), so the git directory is the only anchor git can
    vouch for."""
    git = _git_binary()
    if git is None:
        return None
    dirs = _git_query(
        git,
        path,
        "rev-parse",
        "--path-format=absolute",
        "--git-dir",
        "--git-common-dir",
    )
    if dirs is None:
        return None
    lines = [line.strip() for line in dirs.splitlines() if line.strip()]
    if len(lines) != 2:
        return None
    try:
        git_dir = Path(lines[0]).resolve()
        common = Path(lines[1]).resolve()
    except OSError:
        return None
    return None if git_dir == common else common


def cwd_allowed_error(cwd: str, roots: tuple[Path, ...]) -> str | None:
    try:
        path = Path(cwd).expanduser().resolve()
    except OSError as exc:
        return f"requested cwd cannot be resolved: {exc}"
    if not path.is_dir():
        return f"requested cwd is not a directory: {path}"
    if _under_any(path, roots):
        return None
    # A linked worktree is the repository it belongs to, wherever the user's
    # tooling placed it (git itself, Worktrunk, an IDE); naming the worktree
    # location as a root rots the day that location moves.
    repo = linked_worktree_repo(path)
    if repo is not None and _under_any(repo, roots):
        return None
    allowed = ", ".join(str(root) for root in roots)
    where = f"{path} (a worktree of {repo}, also outside)" if repo else str(path)
    return (
        f"requested cwd is outside allowed roots ({allowed}): {where}. Set "
        f"{_ALLOWED_ROOTS_ENV} before starting the host; on Codex, reinstall "
        "the seat helper with --allowed-root as well."
    )


def _validated_extra_read_dirs(
    raw: Any, cwd: str, roots: tuple[Path, ...]
) -> tuple[str, ...]:
    """Permit rooted paths or the owned sibling artifact of a review worktree."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("extra read dirs must be a list of absolute directories")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not Path(item).is_absolute():
            raise ValueError("extra read dirs must be absolute directories")
        candidate = Path(item)
        path = candidate.resolve()
        if not path.is_dir():
            raise ValueError(f"extra read dir is not a directory: {candidate}")
        if _under_any(path, roots):
            result.append(str(path))
            continue
        worktree = Path(cwd).resolve()
        expected = worktree.parent / "artifact"
        if (
            path != expected
            or candidate != path
            or candidate.is_symlink()
            or re.fullmatch(r"cq-[A-Za-z0-9_-]{1,64}", worktree.name) is None
        ):
            raise ValueError(f"extra read dir is outside allowed roots: {candidate}")
        git = _git_binary()
        dirs = (
            _git_query(
                git,
                worktree,
                "rev-parse",
                "--path-format=absolute",
                "--show-toplevel",
                "--git-dir",
                "--git-common-dir",
            )
            if git is not None
            else None
        )
        lines = dirs.splitlines() if dirs is not None else []
        if len(lines) != 3:
            raise ValueError("extra read dir requires a registered review worktree")
        top, registration, common = (Path(line).resolve() for line in lines)
        if (
            top != worktree
            or not _under_any(common, roots)
            or registration != common / "worktrees" / worktree.name
            or Path((registration / "gitdir").read_text().strip()).resolve()
            != worktree / ".git"
        ):
            raise ValueError("extra read dir requires a matching review registration")
        result.append(str(path))
    return tuple(dict.fromkeys(result))


def _ensure_spool(spool: Path) -> None:
    _ensure_private_dir(spool, parents=True)
    for name in ("requests", "inflight", "results", "cancel"):
        _ensure_private_dir(spool / name, parents=False)


def _sweep_stale_results(spool: Path, *, now: float | None = None) -> None:
    cutoff = (time.time() if now is None else now) - RESULT_TTL_S
    stale_candidates = [
        *(spool / "results").glob("*.json"),
        *(spool / "cancel").glob("*"),
    ]
    for entry in stale_candidates:
        try:
            if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                entry.unlink()
        except OSError:
            continue


def _effective_timeout_s(raw: Any) -> float:
    """A request's timeout: non-numeric or non-positive falls back to the
    default, anything larger than the cap is clamped to it."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _HELPER_DEFAULT_TIMEOUT_S
    if not value > 0:  # also rejects NaN
        return _HELPER_DEFAULT_TIMEOUT_S
    return min(value, HELPER_MAX_TIMEOUT_S)


def _seat_grace_s(seat: str) -> float:
    """Extra time the helper allows past timeout_s so a seat's own backstop
    fires before the helper's. For gemini the grace covers the agent's own
    backstop plus one startup-crash retry; a quota-reflex fallback attempt (a
    second full-length attempt) stays bounded by the helper's wrapper, by
    design."""
    if seat != "gemini":
        return 0.0
    return (
        GEMINI_CLI_TIMEOUT_GRACE_S
        + AGY_STARTUP_CRASH_WINDOW_S
        + AGY_STARTUP_RETRY_DELAY_S
        + 5.0
    )


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _state_path(spool: Path) -> Path:
    return spool / "helper.json"


def helper_state(spool_dir: Path | None = None) -> dict[str, Any] | None:
    try:
        return _read_json(_state_path(spool_dir or default_spool_dir()))
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
        return None


def active_allowed_roots(spool_dir: Path | None = None) -> tuple[Path, ...]:
    """Use a live helper's installed roots, else the environment/defaults."""
    state = helper_state(spool_dir)
    if (
        _helper_pid_from_state(state) is not None
        and state is not None
        and state.get("protocol_version") == HELPER_PROTOCOL_VERSION
    ):
        raw = state.get("allowed_roots")
        if isinstance(raw, list):
            roots = tuple(
                Path(value).expanduser().resolve()
                for value in raw
                if isinstance(value, str) and value.strip()
            )
            if roots:
                return roots
    return default_allowed_roots()


def _helper_pid_from_state(state: dict[str, Any] | None) -> int | None:
    if state is None:
        return None
    try:
        pid = int(state["pid"])
        heartbeat_at = float(state["heartbeat_at"])
        heartbeat_age = time.time() - heartbeat_at
        if not -_HEARTBEAT_MAX_AGE_S <= heartbeat_age <= _HEARTBEAT_MAX_AGE_S:
            return None
        os.kill(pid, 0)
    except (KeyError, TypeError, ValueError, ProcessLookupError):
        return None
    except PermissionError:
        pass
    return pid


def helper_pid(spool_dir: Path | None = None) -> int | None:
    return _helper_pid_from_state(helper_state(spool_dir))


def helper_compatibility_error(spool_dir: Path | None = None) -> str | None:
    spool = spool_dir or default_spool_dir()
    state = helper_state(spool)
    if _helper_pid_from_state(state) is None:
        return (
            f"seat helper is not running at {spool}. Start it outside the "
            "Codex sandbox with `uv run quorum seat-helper`."
        )
    version = state.get("protocol_version") if state is not None else None
    if version != HELPER_PROTOCOL_VERSION:
        observed = "missing" if version is None else str(version)
        return (
            f"seat helper protocol version {observed} is incompatible; expected "
            f"{HELPER_PROTOCOL_VERSION}. Reinstall and restart it outside the Codex "
            "sandbox with `uv run quorum install-seat-helper-launchagent`."
        )
    return None


def build_launchagent_plist(
    *,
    project_root: Path,
    uv_binary: Path,
    seat_binaries: tuple[Path, ...],
    spool_dir: Path | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    log_dir: Path | None = None,
) -> bytes:
    spool = spool_dir or default_spool_dir()
    roots = default_allowed_roots() if allowed_roots is None else allowed_roots
    logs = log_dir or default_log_dir()
    payload = {
        "Label": HELPER_LABEL,
        "ProgramArguments": [
            str(uv_binary),
            "run",
            "--directory",
            str(project_root),
            "quorum",
            "seat-helper",
            "--spool-dir",
            str(spool),
        ],
        "WorkingDirectory": str(project_root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "EnvironmentVariables": {
            "UV_CACHE_DIR": str(project_root / ".uv-cache"),
            _ALLOWED_ROOTS_ENV: _allowed_roots_env(roots),
            "PATH": _path_env(uv_binary, seat_binaries),
        },
        "StandardOutPath": str(logs / "code-quorum-seat-helper.log"),
        "StandardErrorPath": str(logs / "code-quorum-seat-helper.err.log"),
    }
    return plistlib.dumps(payload, sort_keys=False)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


def _run_launchctl(argv: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, check=check, text=True, timeout=30)


def install_launchagent(
    *,
    project_root: Path | None = None,
    uv_binary: Path | None = None,
    seat_binaries: tuple[Path, ...] | None = None,
    spool_dir: Path | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    plist_path: Path | None = None,
    log_dir: Path | None = None,
    load: bool = True,
) -> Path:
    root = (project_root or default_project_root()).resolve()
    try:
        root.relative_to(CODEX_PLUGIN_CACHE.resolve())
    except ValueError:
        pass
    else:
        raise ValueError(
            "project root is inside the replaceable Codex plugin cache: "
            f"{root}. Use --project-root with a stable code-quorum checkout."
        )
    uv = uv_binary.resolve() if uv_binary else _required_binary("uv")
    binaries = seat_binaries or (_required_binary("agy"), _required_binary("claude"))
    if not (root / "pyproject.toml").is_file():
        raise ValueError(f"project root missing pyproject.toml: {root}")
    plist = plist_path or default_launchagent_path()
    logs = log_dir or default_log_dir()
    logs.mkdir(mode=0o755, parents=True, exist_ok=True)
    _atomic_write_bytes(
        plist,
        build_launchagent_plist(
            project_root=root,
            uv_binary=uv,
            seat_binaries=tuple(path.resolve() for path in binaries),
            spool_dir=spool_dir,
            allowed_roots=allowed_roots,
            log_dir=logs,
        ),
    )
    if load:
        domain = f"gui/{os.getuid()}"
        _run_launchctl(["launchctl", "bootout", domain, str(plist)], check=False)
        _run_launchctl(["launchctl", "bootstrap", domain, str(plist)], check=True)
        _run_launchctl(
            ["launchctl", "kickstart", "-k", f"{domain}/{HELPER_LABEL}"],
            check=True,
        )
    return plist


def _required_binary(name: str) -> Path:
    found = shutil.which(name)
    if found is None:
        raise ValueError(f"{name} not found on PATH; cannot install seat helper")
    return Path(found).resolve()


def launchagent_installed(plist_path: Path | None = None) -> bool:
    return (plist_path or default_launchagent_path()).is_file()


def launchagent_status() -> str:
    proc = _run_launchctl(
        ["launchctl", "print", f"gui/{os.getuid()}/{HELPER_LABEL}"], check=False
    )
    return "loaded" if proc.returncode == 0 else "not loaded"


def _result_from_payload(payload: dict[str, Any], seat: str) -> AgentResult:
    raw_reason = payload.get("unavailable_reason")
    unavailable_reason = (
        raw_reason
        if isinstance(raw_reason, str) and raw_reason in UNAVAILABLE_REASONS
        else ""
    )
    return AgentResult(
        agent=str(payload.get("agent", seat)),
        output=str(payload.get("output", "")),
        error=str(payload.get("error", "")),
        returncode=int(payload.get("returncode", 1)),
        duration_s=float(payload.get("duration_s", 0.0)),
        role=str(payload.get("role", "neutral")),
        # A seat that swapped engines mid-run (the agy quota reflex) stamps
        # the model that answered; dropping it here would let run_council
        # re-stamp the configured one across the IPC boundary.
        model=str(payload.get("model", "")),
        unavailable_reason=unavailable_reason,
    )


class SeatHelperAgent(Agent):
    def __init__(
        self,
        seat: str,
        model: str,
        effort: str | None = None,
        model_source: str = "shipped",
        recorded_cli_version: str | None = None,
        timeout_s: float = _HELPER_DEFAULT_TIMEOUT_S,
        spool_dir: Path | None = None,
        poll_interval: float = 0.2,
        extra_read_dirs: Sequence[str] = (),
    ) -> None:
        if seat not in _SUPPORTED_SEATS:
            raise ValueError(f"unknown helper seat {seat!r}")
        self.name = seat
        self.model = model
        self.effort = effort
        self.model_source = model_source
        self.recorded_cli_version = recorded_cli_version
        # Clamp as the helper does, so the serialised timeout and the client
        # deadline agree with what the helper will actually enforce.
        self.timeout_s = _effective_timeout_s(timeout_s)
        self.spool_dir = spool_dir
        self.poll_interval = poll_interval
        self.extra_read_dirs = tuple(extra_read_dirs)

    async def run(self, prompt: str, cwd: str) -> AgentResult:
        return await self._submit(
            {
                "operation": "run",
                "seat": self.name,
                "cwd": cwd,
                "prompt": prompt,
                "model": self.model,
                "effort": self.effort,
                "model_source": self.model_source,
                "recorded_cli_version": self.recorded_cli_version,
                "timeout_s": self.timeout_s,
                "extra_read_dirs": list(self.extra_read_dirs),
            }
        )

    async def check_auth(self, cwd: str) -> AgentResult:
        if self.name != "gemini":
            raise ValueError("helper auth-check supports only the gemini seat")
        return await self._submit(
            {
                "operation": "auth-check",
                "seat": self.name,
                "cwd": cwd,
                "model": self.model,
                "timeout_s": self.timeout_s,
            }
        )

    async def _submit(self, payload: dict[str, Any]) -> AgentResult:
        start = time.monotonic()
        spool = self.spool_dir or default_spool_dir()
        try:
            _ensure_spool(spool)
            # Bound stray results and cancel markers even when the running
            # helper is an older one that never sweeps `cancel/`.
            _sweep_stale_results(spool)
        except OSError as exc:
            return AgentResult(
                agent=self.name,
                output="",
                error=f"seat helper spool unavailable at {spool}: {exc}",
                returncode=HELPER_UNAVAILABLE_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="seat helper",
            )
        helper_error = helper_compatibility_error(spool)
        if helper_error is not None:
            return AgentResult(
                agent=self.name,
                output="",
                error=helper_error,
                returncode=HELPER_UNAVAILABLE_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="seat helper",
            )

        request_id = uuid.uuid4().hex
        request_path = spool / "requests" / f"{request_id}.json"
        result_path = spool / "results" / f"{request_id}.json"
        try:
            _atomic_write_json(
                request_path,
                {
                    "id": request_id,
                    "created_at": time.time(),
                    **payload,
                },
            )
        except OSError as exc:
            return AgentResult(
                agent=self.name,
                output="",
                error=f"seat helper could not queue request at {request_path}: {exc}",
                returncode=HELPER_UNAVAILABLE_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="seat helper",
            )
        deadline = (
            start + self.timeout_s + _seat_grace_s(self.name) + _HELPER_CLIENT_MARGIN_S
        )
        observed_result = False
        try:
            while time.monotonic() < deadline:
                if result_path.exists():
                    observed_result = True
                    try:
                        result = _result_from_payload(
                            _read_json(result_path), self.name
                        )
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        return AgentResult(
                            agent=self.name,
                            output="",
                            error=f"seat helper result was unreadable: {exc}",
                            returncode=1,
                            duration_s=time.monotonic() - start,
                        )
                    result.duration_s = time.monotonic() - start
                    return result
                await asyncio.sleep(self.poll_interval)
        finally:
            if not observed_result and not request_path.exists():
                # The helper already claimed the request, so nobody will read
                # its result: ask it to stop the run (best effort).
                with contextlib.suppress(OSError):
                    (spool / "cancel" / request_id).touch()
            with contextlib.suppress(FileNotFoundError):
                result_path.unlink()
            with contextlib.suppress(FileNotFoundError):
                request_path.unlink()
        return AgentResult(
            agent=self.name,
            output="",
            error=f"seat helper timed out waiting for result {request_id}",
            returncode=HELPER_TIMEOUT_RC,
            duration_s=time.monotonic() - start,
            unavailable_reason="timeout",
        )


async def run_via_helper(
    *,
    seat: str,
    prompt: str,
    cwd: str,
    model: str,
    effort: str | None = None,
    model_source: str = "shipped",
    recorded_cli_version: str | None = None,
    timeout_s: float,
    spool_dir: Path | None = None,
    poll_interval: float = 0.2,
    extra_read_dirs: Sequence[str] = (),
) -> AgentResult:
    """Thin delegate kept for direct callers (tests exercise the polling
    knobs -- poll_interval, spool_dir -- without going through
    SeatHelperAgent's Agent-ABC-shaped run(prompt, cwd) interface); the real
    implementation lives on SeatHelperAgent.run."""
    agent = SeatHelperAgent(
        seat=seat,
        model=model,
        effort=effort,
        model_source=model_source,
        recorded_cli_version=recorded_cli_version,
        timeout_s=timeout_s,
        spool_dir=spool_dir,
        poll_interval=poll_interval,
        extra_read_dirs=extra_read_dirs,
    )
    return await agent.run(prompt, cwd)


async def run_gemini_auth_check_via_helper(
    *,
    cwd: str,
    timeout_s: float = 30.0,
    spool_dir: Path | None = None,
    poll_interval: float = 0.2,
) -> AgentResult:
    agent = SeatHelperAgent(
        seat="gemini",
        model=GEMINI_DEFAULT_MODEL,
        timeout_s=timeout_s,
        spool_dir=spool_dir,
        poll_interval=poll_interval,
    )
    return await agent.check_auth(cwd)


async def _run_request(
    payload: dict[str, Any], *, allowed_roots: tuple[Path, ...]
) -> AgentResult:
    operation = str(payload.get("operation") or "run")
    raw_seat = payload.get("seat")
    raw_cwd = payload.get("cwd")
    raw_prompt = payload.get("prompt")
    seat = raw_seat if isinstance(raw_seat, str) else ""
    cwd = raw_cwd if isinstance(raw_cwd, str) else ""
    prompt = raw_prompt if isinstance(raw_prompt, str) else ""
    if seat not in _SUPPORTED_SEATS:
        return AgentResult(
            agent=seat or "unknown",
            output="",
            error=f"unknown helper seat {seat!r}",
            returncode=1,
            unavailable_reason="seat helper",
        )
    if operation not in {"run", "auth-check"}:
        return AgentResult(
            agent=seat,
            output="",
            error=f"unknown helper operation {operation!r}",
            returncode=1,
            unavailable_reason="seat helper",
        )
    if operation == "auth-check" and seat != "gemini":
        return AgentResult(
            agent=seat,
            output="",
            error="helper auth-check supports only the gemini seat",
            returncode=1,
            unavailable_reason="seat helper",
        )
    if not cwd or (operation == "run" and not prompt):
        return AgentResult(
            agent=seat,
            output="",
            error=(
                "seat helper request must include non-empty cwd"
                + (" and prompt" if operation == "run" else "")
            ),
            returncode=1,
            unavailable_reason="seat helper",
        )
    allowed_error = await asyncio.to_thread(cwd_allowed_error, cwd, allowed_roots)
    if allowed_error is not None:
        return AgentResult(
            agent=seat,
            output="",
            error=allowed_error,
            returncode=1,
            unavailable_reason="seat helper",
        )
    try:
        extra_read_dirs = await asyncio.to_thread(
            _validated_extra_read_dirs,
            payload.get("extra_read_dirs"),
            cwd,
            allowed_roots,
        )
        if extra_read_dirs and seat != "gemini":
            raise ValueError("extra read dirs are supported only for the gemini seat")
    except (OSError, ValueError) as exc:
        return AgentResult(
            agent=seat,
            output="",
            error=f"invalid extra read directory request: {exc}",
            returncode=1,
            unavailable_reason="seat helper",
        )
    default_model = CLAUDE_DEFAULT_MODEL if seat == "claude" else GEMINI_DEFAULT_MODEL
    model = str(payload.get("model") or default_model)
    model_source = str(payload.get("model_source") or "shipped")
    raw_recorded_version = payload.get("recorded_cli_version")
    recorded_cli_version = (
        str(raw_recorded_version) if raw_recorded_version is not None else None
    )
    timeout_s = _effective_timeout_s(
        payload.get("timeout_s", _HELPER_DEFAULT_TIMEOUT_S)
    )
    agent: Agent
    if seat == "claude":
        effort = str(payload.get("effort") or CLAUDE_DEFAULT_EFFORT)
        if effort not in CLAUDE_VALID_EFFORTS:
            return AgentResult(
                agent=seat,
                output="",
                error=(
                    f"seat helper request effort {effort!r} is not one of "
                    f"{', '.join(sorted(CLAUDE_VALID_EFFORTS))}"
                ),
                returncode=1,
                unavailable_reason="seat helper",
            )
        agent = ClaudeAgent(model=model, effort=effort, model_source=model_source)
    else:
        gemini_agent = GeminiCliAgent(
            model=model,
            print_timeout=timeout_s,
            model_source=model_source,
            recorded_cli_version=recorded_cli_version,
            extra_read_dirs=extra_read_dirs,
        )
        if operation == "auth-check":
            try:
                return await asyncio.wait_for(
                    gemini_agent.check_auth(cwd), timeout=timeout_s
                )
            except TimeoutError:
                return AgentResult(
                    agent=seat,
                    output="",
                    error=f"{seat} helper auth-check timed out after {timeout_s:g}s",
                    returncode=HELPER_TIMEOUT_RC,
                    unavailable_reason="timeout",
                )
        agent = gemini_agent
    try:
        return await asyncio.wait_for(
            agent.run(prompt, cwd), timeout=timeout_s + _seat_grace_s(seat)
        )
    except TimeoutError:
        return AgentResult(
            agent=seat,
            output="",
            error=f"{seat} helper request timed out after {timeout_s:g}s",
            returncode=HELPER_TIMEOUT_RC,
            unavailable_reason="timeout",
        )


def _valid_request_id(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 32:
        return None
    return value if all(ch in _REQUEST_ID_CHARS for ch in value) else None


async def _process_one_request(
    path: Path,
    spool: Path,
    *,
    allowed_roots: tuple[Path, ...],
    limiter: asyncio.Semaphore | None = None,
    poll_interval: float = 0.2,
) -> bool:
    try:
        payload = _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return False
    request_id = _valid_request_id(payload.get("id"))
    if request_id is None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return False
    inflight = spool / "inflight" / path.name
    try:
        os.replace(path, inflight)
    except FileNotFoundError:
        return False
    cancel_marker = spool / "cancel" / request_id
    try:
        # The limiter is taken after the claim above, so a request waiting
        # for a slot is already ours and can never be picked up twice.
        async with limiter if limiter is not None else contextlib.nullcontext():
            task = asyncio.ensure_future(
                _run_request(payload, allowed_roots=allowed_roots)
            )
            try:
                while True:
                    done, _ = await asyncio.wait({task}, timeout=poll_interval)
                    if done:
                        break
                    if cancel_marker.exists():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        with contextlib.suppress(FileNotFoundError):
                            cancel_marker.unlink()
                        return False
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
            result = task.result()
        _atomic_write_json(spool / "results" / f"{request_id}.json", asdict(result))
    finally:
        with contextlib.suppress(FileNotFoundError):
            inflight.unlink()
    return True


async def serve_helper(
    *,
    spool_dir: Path | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    poll_interval: float = 0.2,
    once: bool = False,
) -> None:
    spool = spool_dir or default_spool_dir()
    roots = default_allowed_roots() if allowed_roots is None else allowed_roots
    _ensure_spool(spool)
    _sweep_stale_results(spool)
    started_at = time.time()

    def _write_state() -> None:
        _atomic_write_json(
            _state_path(spool),
            {
                "pid": os.getpid(),
                "protocol_version": HELPER_PROTOCOL_VERSION,
                "code_quorum_version": __version__,
                "started_at": started_at,
                "heartbeat_at": time.time(),
                "spool_dir": str(spool),
                "allowed_roots": [str(root) for root in roots],
            },
        )

    _write_state()
    last_heartbeat = time.monotonic()
    tasks: set[asyncio.Task[bool]] = set()
    limiter = asyncio.Semaphore(HELPER_MAX_INFLIGHT)
    try:
        while True:
            now = time.monotonic()
            if now - last_heartbeat >= _HEARTBEAT_INTERVAL_S:
                _sweep_stale_results(spool)
                _write_state()
                last_heartbeat = now
            for request in sorted((spool / "requests").glob("*.json")):
                if once and tasks:
                    break
                tasks.add(
                    asyncio.create_task(
                        _process_one_request(
                            request,
                            spool,
                            allowed_roots=roots,
                            limiter=limiter,
                            poll_interval=poll_interval,
                        )
                    )
                )
            if once and tasks:
                await asyncio.gather(*tasks)
                return
            done = {task for task in tasks if task.done()}
            for task in done:
                with contextlib.suppress(Exception):
                    task.result()
            tasks.difference_update(done)
            await asyncio.sleep(poll_interval)
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(FileNotFoundError):
            _state_path(spool).unlink()
