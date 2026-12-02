import asyncio
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from ..model_config import (
    append_recorded_source_hint,
    probe_cli_version,
    resolve_seat_choice,
)
from .base import (
    Agent,
    AgentResult,
    allowlisted_seat_subprocess_env,
    communicate_or_kill,
    has_usage_limit_diagnostic,
)

logger = logging.getLogger(__name__)

PRIVATE_HOME_PREFIX = "code-quorum-codex-home-"
AUTH_NAME = "auth.json"
LOCK_NAME = "auth.lock"

# Council seat defaults. Unlike every other seat, `codex exec` was invoked with no
# --model, so the seat floated with the ambient ~/.codex config (observed silently
# running GPT-5.3 Spark when a session set it) -- non-deterministic council
# composition. Pin the model AND reasoning effort so a council run is reproducible
# regardless of the developer's codex config. Reasoning effort rides `-c` because
# codex exec has no dedicated flag; the key matches ~/.codex/config.toml's
# `model_reasoning_effort` and the value is TOML-quoted, per `codex exec --help`.
# Use Sol for ordinary calls; skystorm supplies an explicit Astra model. Keep
# medium as the unconfigured effort: the former sol/xhigh pin exceeded the
# council's old 600s budget on review prompts (options-omega, 2026-07-20).
DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_EFFORT = "medium"
MODEL_ENV_VAR = "CODE_QUORUM_CODEX_MODEL"
EFFORT_ENV_VAR = "CODE_QUORUM_CODEX_EFFORT"

# codex's ReasoningEffort enum (grounded from the codex binary's serde variants).
# The effort rides an untyped `-c model_reasoning_effort=` override, so a typo
# would otherwise reach `codex exec` and either error opaquely or silently fall
# back. Validate the env override against this set and fail loud, mirroring
# make_gemini_agent rejecting an unknown backend. Model is deliberately NOT
# whitelisted -- model ids are an open, fast-moving set.
VALID_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "ultra"})


def _real_codex_home() -> Path:
    """The user's real Codex home: $CODEX_HOME when set and non-empty, else
    ~/.codex. A module seam so tests redirect it before anything writes."""
    configured = os.environ.get("CODEX_HOME")
    if configured:
        return Path(configured)
    return Path.home() / ".codex"


def _stage_private_codex_home() -> Path:
    """Create a private HOME whose .codex holds only links to the real auth files.

    With the user's real HOME, codex scans ~/.agents/skills and ~/.codex/skills
    and tells the model about the user's personal skills; a review once
    returned a handoff note because the model followed a skill named
    `handoff`. A private home has no skills, config or rules to load.

    auth.json is a symlink, not a copy. Codex 0.149.0 (open and truncate),
    0.169.0 (resolves the link before replacing) and 0.173.0 ("Symlinks retain
    their target", locked write) all write a refreshed login to the real file,
    so this seat never writes the real auth.json and never reads its contents.
    auth.lock is linked too: Codex takes it inside CODEX_HOME before it checks
    and saves the login, so the seat and the user's own Codex take turns on a
    refresh (a peer saw a login write finish while the real auth.lock was held
    when only auth.json was linked, and wait once the lock was linked). The lock
    is linked even if the real one does not exist yet: Codex creates it through
    the link. auth.json.lock is not linked; Codex takes it beside the resolved
    target. A missing real auth.json is not an error here: no links are made,
    and codex reports its own not-logged-in message."""
    root = Path(tempfile.mkdtemp(prefix=PRIVATE_HOME_PREFIX)).resolve()
    try:
        codex_dir = root / ".codex"
        codex_dir.mkdir(mode=0o700)
        real_auth = _real_codex_home() / AUTH_NAME
        if real_auth.is_file():
            (codex_dir / AUTH_NAME).symlink_to(real_auth.absolute())
            (codex_dir / LOCK_NAME).symlink_to(
                (_real_codex_home() / LOCK_NAME).absolute()
            )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def _retire_private_codex_home(root: Path) -> None:
    """Delete the private home. Never writes to the real auth.json.

    While the private auth.json is still the symlink we made, Codex wrote any
    refresh through it to the real file, and removing the home only unlinks it
    (shutil.rmtree never follows a symlink). If a link should be there and is
    not intact (the private auth.json is missing, a regular file, or a link to
    somewhere else), Codex replaced or removed it, which no checked Codex
    version does when it keeps file storage; the real login was left unchanged,
    so say so once.

    Call it synchronously from a coroutine's cleanup, never through
    asyncio.to_thread (see _retire_private_agy_home: a cancel that lands while
    the work item is queued cancels it and the home survives)."""
    try:
        private_auth = root / ".codex" / AUTH_NAME
        expected = (_real_codex_home() / AUTH_NAME).absolute()
        if expected.is_file() and not (
            private_auth.is_symlink() and os.readlink(private_auth) == str(expected)
        ):
            logger.warning(
                "codex replaced or removed the auth.json link in its private "
                "home; the real auth.json was left unchanged. If codex now "
                "reports it is signed out, run `codex login`."
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _subprocess_env(private_root: Path) -> dict[str, str]:
    # The seat runs in a private HOME and CODEX_HOME that hold only a link to
    # the real auth.json, so codex finds no personal skills, config or rules
    # to load. This is not filesystem confinement: the read-only shell can
    # still read files under the real home by absolute path. The shared
    # runtime allowlist omits unrelated credential environment variables.
    env = allowlisted_seat_subprocess_env()
    env["HOME"] = str(private_root)
    env["CODEX_HOME"] = str(private_root / ".codex")
    return env


# Sandbox notice prepended to every prompt. Unlike the gemini/opencode seats,
# codex HAS a shell tool -- but it runs `-s read-only` with escalation denied.
# Without an explicit notice, a seat can spend its turn on denied test and
# escalation requests and return nothing. Mirrors gemini's
# COUNCIL_SYSTEM_INSTRUCTIONS read-only paragraph; codex exec has no separate
# system-prompt channel, so this rides the stdin prompt.
SANDBOX_NOTICE = """\
Your shell runs in a read-only sandbox and sandbox escalation is always \
denied -- do not request it. Never attempt to run test suites, builds, \
installs, or any command that writes files (even to /tmp): they will fail. \
Verify claims by reading code with read-only commands, and where a test run \
would settle a question, recommend the exact command instead of running it. \
You are non-interactive: no one can approve commands or answer follow-ups; \
state assumptions explicitly and always finish with your full answer as text."""


class CodexAgent(Agent):
    name = "codex"
    default_role = "skeptic"

    def __init__(
        self,
        binary: str = "codex",
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        model_source: str = "shipped",
    ):
        self.binary = binary
        self.model = model
        self.effort = effort
        # Set by make_codex_agent from resolve_model's (model, source); a
        # direct construction (tests, other callers) defaults to "shipped".
        # Threaded through so a failed run can point at `quorum setup-models`
        # only when the model actually came from a recorded choice (see
        # run()) -- mirrors the gemini seat's model_source precedent.
        self.model_source = model_source

    def build_prompt(self, prompt: str) -> str:
        """Prepend the read-only sandbox notice; it must precede the whole
        prompt (including the stance prefix) so the constraint frames every
        instruction that follows. Every codex seat runs read-only (no
        production caller constructs otherwise), so this always applies."""
        return f"{SANDBOX_NOTICE}\n\n{prompt}"

    def build_command(self, cwd: str, output_file: str) -> list[str]:
        return [
            self.binary,
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--cd",
            cwd,
            "-s",
            "read-only",
            "-m",
            self.model,
            "-c",
            f'model_reasoning_effort="{self.effort}"',
            # Keep the login in a file. With the `auto` store and an OS keyring,
            # Codex can save a refreshed login under a keyring entry keyed to
            # the throwaway CODEX_HOME and remove the auth.json link.
            "-c",
            'cli_auth_credentials_store="file"',
            "-o",
            output_file,
            "-",
        ]

    async def run(self, prompt: str, cwd: str) -> AgentResult:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, prefix="quorum-codex-"
        ) as f:
            output_path = f.name

        # Single outer try/finally so cancellation (e.g. council timeout)
        # cannot skip the unlink — otherwise every timed-out codex call
        # leaks /tmp/quorum-codex-*.txt. The private home is retired in the
        # same finally, synchronously, for the same reason.
        private_root: Path | None = None
        try:
            private_root = _stage_private_codex_home()
            cmd = self.build_command(cwd=cwd, output_file=output_path)
            start = time.monotonic()
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    env=_subprocess_env(private_root),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            except FileNotFoundError:
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=f"{self.binary} not found on PATH",
                    returncode=127,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="not installed",
                )
            _, stderr = await communicate_or_kill(
                proc, self.build_prompt(prompt).encode("utf-8"), pgid=proc.pid
            )
            duration = time.monotonic() - start

            try:
                output = Path(output_path).read_text(encoding="utf-8", errors="replace")
            except FileNotFoundError:
                output = ""

            returncode = proc.returncode or 0
            error = stderr.decode("utf-8", errors="replace").strip()
            unavailable_reason = (
                "usage limit"
                if returncode != 0 and has_usage_limit_diagnostic(error)
                else ""
            )
            if returncode not in (0, 127):
                # 127 (binary missing) is definitely not a model problem --
                # the hint would mislead. Every other nonzero exit could be
                # (an unknown model id, among other things), so it gets the
                # conditional pointer.
                error = append_recorded_source_hint(
                    error, self.model, self.model_source
                )
            return AgentResult(
                agent=self.name,
                output=output.strip(),
                error=error,
                returncode=returncode,
                duration_s=duration,
                unavailable_reason=unavailable_reason,
            )
        finally:
            try:
                if private_root is not None:
                    _retire_private_codex_home(private_root)
            finally:
                Path(output_path).unlink(missing_ok=True)


def _codex_version(binary: str = "codex") -> str | None:
    """Best-effort installed codex version (e.g. "0.147.0"), or None if it
    can't be determined. Module seam so tests override it without spawning a
    real subprocess; delegates to model_config.probe_cli_version, the
    probe+cache shared by every seat's CLI version check."""
    return probe_cli_version(binary)


def make_codex_agent(model_override: str | None = None) -> CodexAgent:
    """Build the codex seat, pinning model + reasoning effort so it never floats
    with the ambient ~/.codex config. Model resolves an explicit per-run model > env
    CODE_QUORUM_CODEX_MODEL > a recorded `quorum setup-models` choice > the
    shipped DEFAULT_MODEL. Effort resolves env CODE_QUORUM_CODEX_EFFORT > a
    recorded choice's `effort` > DEFAULT_EFFORT; both the env value and the
    recorded value are validated inside resolve_seat_choice (a disabled
    table's effort skips load-time validation). When a recorded choice
    exists, compares the
    installed codex version against the version recorded at choice time and
    warns once (never fails) on drift -- the recorded model still runs.
    Surrounding whitespace is trimmed and a blank override keeps the ladder."""
    model, effort, source = resolve_seat_choice(
        "codex",
        model_env_var=MODEL_ENV_VAR,
        effort_env_var=EFFORT_ENV_VAR,
        shipped_model=DEFAULT_MODEL,
        shipped_effort=DEFAULT_EFFORT,
        valid_efforts=VALID_EFFORTS,
        effort_label="codex reasoning effort",
        version_fn=_codex_version,
        per_run=model_override,
    )
    return CodexAgent(model=model, effort=effort, model_source=source)
