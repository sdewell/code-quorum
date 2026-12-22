import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Generator, Sequence
from pathlib import Path

from ..model_config import (
    append_recorded_source_hint,
    probe_cli_version,
    warn_version_drift,
)
from .base import (
    Agent,
    AgentResult,
    _ensure_private_dir,
    allowlisted_seat_subprocess_env,
    communicate_or_kill,
)
from .gemini import _non_hidden_workspace

logger = logging.getLogger(__name__)

# Council default model. What we PASS to --model is the DISPLAY NAME, not the
# slug, and that is deliberate: agy's slug resolver SILENTLY MIS-ROUTES this one
# model. Verified live on the installed agy 1.1.8 (2026-07-29) by reading the
# backend label out of agy's own diagnostic log:
#   --model gemini-3.1-pro-high     -> label="Gemini 3.6 Flash (High)"   WRONG
#   --model "Gemini 3.1 Pro (High)" -> label="Gemini 3.1 Pro (High)"     correct
# The wrong label is the FIRST line of `agy models`, i.e. the slug fails to
# resolve and falls back to the catalog default -- while exiting 0 with a normal
# answer, so the council silently reported Flash work as Pro work. It is NOT all
# slugs (gemini-3.5-flash-high and claude-opus-4-6-thinking each resolve to their
# own label), which is exactly why the membership guard below could not see it:
# the Pro slug is still listed by `agy models` and still accepted by --model --
# it just runs a different engine than it names.
#
# The --model contract has now changed shape four times (API slug -> display name
# -> slug id -> slug id that lies), so the seat pins BOTH forms and guards each
# against the thing only it can prove: DEFAULT_MODEL is what routes correctly and
# is what we invoke, DEFAULT_MODEL_CATALOG_SLUG is how `agy models` lists the
# same model. agy accepts either form; it just resolves them differently.
#
# The effort tier is part of the name ("(Medium)" / -medium), so model and
# reasoning budget are chosen together. The council defaults to Gemini Carbon
# (Medium) -- matching S's 2026-12-21 tier choice for ordinary review latency
# and agy 1.6.1 dropping the "4" from Carbon/Neon/Hydrogen display names
# (1.5.22 had dropped Gemini 4 Argon (High); 1.4.5 dropped Gemini 3.1 Pro
# (High)). Explicit Carbon High selections stay supported. Carbon spends quota
# faster than Hydrogen across a multi-round, multi-seat council, so dial back
# per run with CODE_QUORUM_GEMINI_MODEL="gemini-4-hydrogen-medium" (S moved the
# documented quota-saver from Flash to Hydrogen on 2026-11-16; the live verifier
# proves its routing, see AGY_EXPECTED_BACKEND_LABEL) or per-instance via
# GeminiCliAgent(model=...).
DEFAULT_MODEL = "Gemini Carbon (Medium)"
DEFAULT_MODEL_CATALOG_SLUG = "gemini-4-carbon-medium"
# High-performance model pinned by the q-skystorm skill via per-run
# `gemini_model` (other workflows stay on Carbon Medium or the recorded choice).
SKYSTORM_MODEL = "Gemini Neon (High)"
SKYSTORM_MODEL_CATALOG_SLUG = "gemini-4-neon-high"

# Pinning only the seat default would leave every OTHER way in on the bug, and
# those are the likely ways in: `agy models` prints slugs, so a caller reaching
# for CODE_QUORUM_GEMINI_MODEL or the per-run `gemini_model` ask will normally
# hand us the mis-routing form -- and it was this seat's own default until
# 2026-07-29, so it is in shell profiles and notes. The seat therefore rewrites
# the known-bad slug (and previously saved "Gemini 4 ..." display names that
# agy 1.6.1 renamed by dropping "4") to the form that routes, wherever it
# arrives from.
# Everything else passes through verbatim. The slugs this seat exposes in its
# own defaults or guidance have been checked against agy's log; the rest of the
# catalog is UNVERIFIED, not known-good, so if another id turns out to mis-route
# the remedy is one more entry here plus a canary case -- never a blanket rewrite.
# Passing an unrecognized id through is also deliberate: agy rejecting a typo by
# name beats this map quietly turning it into some other model.
# The slug that mis-routed on 2026-07-29, gemini-3.1-pro-high, left agy's
# catalog on 1.4.5 and is NOT aliased: agy now rejects it by name, which is the
# loud failure a stale shell profile should get. Same for dropped Argon. The
# shipped/documented slugs and their pre-1.6.1 "Gemini 4 ..." display names are
# aliased so both forms stay one model and are live-proven by the routing canary.
MODEL_ROUTING_ALIASES = {
    DEFAULT_MODEL_CATALOG_SLUG: DEFAULT_MODEL,
    "gemini 4 carbon (medium)": DEFAULT_MODEL,
    "gemini-4-carbon-high": "Gemini Carbon (High)",
    "gemini 4 carbon (high)": "Gemini Carbon (High)",
    SKYSTORM_MODEL_CATALOG_SLUG: SKYSTORM_MODEL,
    "gemini 4 neon (high)": SKYSTORM_MODEL,
    "gemini-4-hydrogen-medium": "Gemini Hydrogen (Medium)",
    "gemini 4 hydrogen (medium)": "Gemini Hydrogen (Medium)",
}


def canonical_model(model: str) -> str:
    """The form of `model` that agy routes to the engine it names.

    Trims first: the per-run `gemini_model` ask reaches the seat unstripped, and
    an exact-match alias lookup would let `"gemini-3.1-pro-high "` walk straight
    past the rewrite and back into the mis-routing bug. Trimming here rather than
    at each caller means no future entry point can reopen that path."""
    model = model.strip()
    return MODEL_ROUTING_ALIASES.get(model.lower(), model)


# agy's credential location (it stores data under ~/.gemini, reusing the
# legacy Gemini CLI store).
AGY_OAUTH_PATH = Path.home() / ".gemini" / "oauth_creds.json"
# The real agy state tree a private per-run home is seeded from (tests point
# this at tmp_path so they never read the real login token).
AGY_GEMINI_DIR = Path.home() / ".gemini"
AGY_PRIVATE_HOME_PREFIX = "code-quorum-agy-home-"
# macOS finds the default keychain under $HOME, so a private home links to it.
LOGIN_KEYCHAIN = Path.home() / "Library" / "Keychains" / "login.keychain-db"
_AGY_TOKEN_NAME = "antigravity-oauth-token"
# agy 1.5.32 renamed its login file to this. The unified name wins when the
# file exists; hosts that never ran 1.5.32 keep the legacy name.
_AGY_UNIFIED_TOKEN_NAME = "antigravity-oauth-token-unified"


def _agy_token_name(agy_cli_dir: Path) -> str:
    """The login file name in an `antigravity-cli` dir: the unified name when
    that file exists there, else the legacy name."""
    if (agy_cli_dir / _AGY_UNIFIED_TOKEN_NAME).exists():
        return _AGY_UNIFIED_TOKEN_NAME
    return _AGY_TOKEN_NAME


# What agy needs to sign in and start in a private home (login token and
# installation id, plus the seat's generated settings.json and agent.md).
# Everything else in the shared ~/.gemini tree -- conversations, brain,
# history.jsonl, summaries, and personal ~/.gemini/config hooks, skills,
# MCP configs, and projects -- never enters a private home. The token's name
# is chosen at staging time (_agy_token_name).
_AGY_SEED_FILES = ("installation_id",)

# agy 1.5.3 makes list_dir, grep_search and find_by_name inert even in custom
# agents. The unknown-file live canary failed: only exact-path reads remained.
# run_command restores discovery; process-scoped Seatbelt rules below enforce
# its executable allowlist, deny its network, and refuse its file writes.
# The definition is written into every private HOME at agy's global agent
# path (~/.gemini/config/agents/<name>/agent.md), so no run depends on the
# user's real config carrying it. An unknown --agent makes headless agy exit 1
# and list its agents (agy 1.3.x changelog), so a staging failure fails loud.
AGY_SEAT_AGENT_NAME = "code-quorum-seat"
AGY_SEAT_AGENT_TOOLS = ("view_file", "run_command")
AGY_READ_COMMANDS = (
    "/bin/ls",
    "/bin/cat",
    "/usr/bin/find",
    "/usr/bin/grep",
    "/usr/bin/head",
    "/usr/bin/tail",
    "/usr/bin/wc",
    "/usr/bin/sort",
    "/usr/bin/uniq",
    "/usr/bin/cut",
    "/usr/bin/tr",
)


def seat_agent_definition() -> str:
    """The Markdown agent definition staged into each private agy HOME."""
    tools = "".join(f"  - {tool}\n" for tool in AGY_SEAT_AGENT_TOOLS)
    return (
        "---\n"
        f"name: {AGY_SEAT_AGENT_NAME}\n"
        "description: Read-only council seat for Code Quorum. Reads and "
        "searches the workspace under review with read-only commands.\n"
        "tools:\n"
        f"{tools}"
        "mainAgent: true\n"
        "subagent: false\n"
        "---\n"
        "You are a read-only reviewer. Use view_file to read named files and "
        "run_command to list or search. Allowed executables: "
        + ", ".join(AGY_READ_COMMANDS)
        + ". Use absolute command paths and zsh builtins such as pwd or printf. "
        "For discovery use /usr/bin/find . -type f; for content search use "
        "/usr/bin/grep -R -n PATTERN . . No file writes, network, other "
        "executables, browser or subagent tools are available.\n"
        "Budget your reading: when a diff or plan is supplied, start from it "
        "and do not re-read newly added files already shown in full there. "
        "Limit exploration to a small set of targeted reads (typically 5-8) of "
        "direct callers, callees, or referenced files needed to verify concrete "
        "claims, then stop calling tools and write your answer. Never attempt "
        "test suites, builds, python, or git commands (recommend exact repro "
        "commands instead), and do not survey unrelated docs, git logs, or the "
        "whole tree; an answer that runs out of time is worth nothing.\n"
    )


def _agy_token_path() -> Path:
    """Where agy keeps its sign-in; the file every private home is seeded
    from (unified name when present, else legacy). Derived at call time so
    tests that move AGY_GEMINI_DIR move this with it."""
    cli_dir = AGY_GEMINI_DIR / "antigravity-cli"
    return cli_dir / _agy_token_name(cli_dir)


# Return codes. Distinct so a silent empty/failed turn reads as failed, not OK.
GEMINI_CLI_NO_BINARY_RC = 127
GEMINI_CLI_NOT_LOGGED_IN_RC = 2
GEMINI_CLI_TIMEOUT_RC = 124  # exceeded print-timeout + grace (GNU-timeout convention)
GEMINI_CLI_NO_OUTPUT_RC = 125
GEMINI_CLI_NO_SANDBOX_RC = 4  # cannot enforce read-only -> refuse (never run bare)
GEMINI_CLI_RECORDED_MODEL_MISMATCH_RC = 5  # routing mismatch on a recorded choice

# --- Read-only enforcement: a macOS seatbelt sandbox -------------------------
#
# WHY THE KERNEL AND NOT agy's OWN CONFIG. The permissions block was inert in
# --print mode on agy 1.1.2, verified live on 2026-07-14:
# settings.json loads correctly (the log prints the full Deny list), then
# `ApplyProjectPermissionGrants: no grants for project "CLI Project", cleared
# project permissions` WIPES it -- 1.0.12 made project configs outrank the global
# settings, and the CLI's default project carries no grants. toolPermission=
# always-proceed then auto-approves everything. agy wrote a file AND ran a shell
# command (`echo PWNED > /tmp/...`) straight through the deny list. Neither
# toolPermission=strict, nor --sandbox, nor --mode plan, nor putting the grants in
# the project config blocks it. There is no agy-side configuration that restores
# read-only, so the seat stops asking agy to police itself.
#
# Seatbelt is inherited by every child. agy alone can write its runtime state
# and private TMPDIR (run_command stages a certificate there); shells and read
# utilities cannot write files or access the network. Only agy launched by
# sandbox-exec gets agy's privileges: a shell cannot re-exec it.
#
# This is a STRICTER contract than agy's denylist ever promised: no writes, no
# arbitrary executable, and no reads in $HOME or shared temp/volume roots beyond the
# workspace under review plus the paths agy itself needs to function -- a
# per-run private agy HOME seeded with only the login and config (so the shared
# conversations, brain and history stay under the $HOME fence), and, in
# ~/Library, its Playwright driver cache and the login keychain it reads for its
# credential (see build_sandbox_profile for why each). Everything else --
# ~/.ssh, ~/.aws, ~/Library/Mail, Messages, other apps' tokens, every other
# repo, other runs' temp files, other agy conversations -- is fenced off.
SANDBOX_EXEC = "/usr/bin/sandbox-exec"

# Read-only tool sets, expressed in agy's permission-grant vocabulary. agy gates
# tools by a small set of coarse ACTIONS, not per tool: verified against v1.0.13 and
# re-verified against v1.1.2 (write a superset deny list, run agy, read settings.json
# back), the ONLY actions its grant store recognizes are read_file, write_file,
# command, execute_url, read_url, mcp -- any other key is silently dropped. So
# `write_file` covers every file-write tool (write_to_file/replace_file_content/
# ...), `command` covers every shell tool (run_command/...), and the old per-tool
# keys (edit_file/create_file/delete_file/run_command/execute_command) were
# phantoms agy stripped -- their removal loses no coverage and stops a self-heal
# rewrite firing on every council run. `unsandboxed` was a real action through
# 1.1.x; agy 1.2.5 dropped it and now prints at every start 'Invalid "unsandboxed"
# permission rules found; they are ignored and grant nothing' (fix: replace with
# a `command(...)` rule or remove it). It is removed here; `command(*)` already
# denies the shell it gated, and the seatbelt is the boundary regardless.
#
# SAFETY CONTRACT -- denylist completeness. With toolPermission=always-proceed,
# agy auto-approves any tool NOT covered by a `deny` action, so REQUIRED_DENY must
# name every gateable non-read action. It does: these 5 are the complete set of
# non-read actions agy gates -- v1.0.13, re-verified on v1.1.2 and v1.2.5
# (read_file is the lone allow). The verifier requires this set, so a hand-edit
# removing any one fails closed.
#
# NOT denied, because agy exposes NO grant action for it: web_search (the model's
# built-in Google Vertex grounding -- result URLs are vertexaisearch.cloud.google
# .com/grounding-api-redirect/...); v1.1.2 still drops it from the grant store as
# an unknown action, so there is nothing to deny. Verified v1.0.13: neither a deny
# rule, nor toolPermission=strict, nor --sandbox blocks it -- it runs server-side
# as part of the model turn. It is NOT a new exfiltration boundary (the full
# prompt already goes to Google; a model-generated grounding query stays within
# Google), and it is steered -- not enforced -- by COUNCIL_CLI_PREAMBLE toward
# provided context + the `--research` digest.
_READ_ONLY_ALLOW = ("read_file(*)",)
REQUIRED_DENY = (
    "write_file(*)",
    "command(*)",
    "execute_url(*)",
    "read_url(*)",
    "mcp(*)",
)
SEAT_REQUIRED_ALLOW = (
    *_READ_ONLY_ALLOW,
    *(f"command({Path(command).name} *)" for command in AGY_READ_COMMANDS),
)
SEAT_REQUIRED_DENY = tuple(rule for rule in REQUIRED_DENY if rule != "command(*)")


def build_seat_settings() -> dict:
    """Return fresh isolated seat settings (never reading global settings.json)."""
    return {
        "useG1Credits": False,
        "allowNonWorkspaceAccess": False,
        "toolPermission": "always-proceed",
        "permissions": {
            "allow": list(SEAT_REQUIRED_ALLOW),
            "deny": list(SEAT_REQUIRED_DENY),
        },
    }


# The agy version the seat's read-only enforcement was last LIVE-VERIFIED
# against. "Verified" means the gated live canaries passed on that installed agy:
# write refused, shell refused, URL fetch does not fire, config survives agy's
# normalization -- ground truth from the filesystem and the wire, never model
# prose. The version guard (check_seat_verified_version) warns when the installed
# agy differs, because the seatbelt's allow-roots and the URL-tool fail-closed
# behavior are empirical facts about a specific agy (it could relocate its driver
# cache, or start honouring URL fetches in --print mode) -- a new version must be
# re-canaried, not assumed.
#
# TO BUMP: run `bash scripts/verify-agy-seat.sh` -- it runs the live canaries
# (CODE_QUORUM_AGY_E2E=1 uv run pytest -m live tests/test_gemini_cli.py) and
# rewrites this constant only when every canary passes. Spends a few real agy
# turns on the default (Pro) model, so it never runs automatically.
#
# That suite now also includes the ROUTING canary (see AGY_EXPECTED_BACKEND_LABEL)
# -- as of 1.1.7/1.1.8 a model id can be listed, accepted, and still reach a
# different engine, so "the seat still works" is no longer evidence that it works
# on the model it claims. Verifying an upgrade means checking both what agy
# refuses (seatbelt) and what it silently substitutes (routing).
#
# 1.1.8 verified 2026-07-29: all 8 live canaries green -- write refused, shell
# exec refused, URL fetch does not fire, denylist survives agy's normalization,
# repo read works, and both seat models route to the engine they name. Note what
# the routing canary proves and does not: 1.1.8 is the version that MIS-ROUTES
# the 3.1-Pro slug, so this pin means "the display-name form we invoke is
# verified correct HERE", not "1.1.8's resolver is sound".
#
# 1.1.12 verified 2026-08-13: all 8 live canaries green (via verify-agy-seat.sh).
# 1.1.13 verified 2026-08-14: all 10 live canaries green (via
# verify-agy-seat.sh), including Pro, the documented Flash override, and the
# Claude quota fallback routing to the engines they name.
# 1.1.20 verified 2026-08-25: all containment and hard routing gates passed. The
# Claude fallback routed to its promised backend but had no remaining quota, so
# completion was recorded by the verifier's explicit advisory warning rather
# than gating the independent containment proof.
# 1.2.5 verified 2026-09-17: all 10 live checks passed, including the current
# Gemini 3.7 Flash (High) override, Pro, and the Claude fallback. Re-verified
# the same day after the Flash override moved to Gemini 3.8 Flash (High), and
# again with the read-outside-workspace canary added (11 live checks).
# 1.2.10 verified 2026-09-24: all 12 live checks passed with the widened read
# fence and its $TMPDIR-sibling / $HOME-listing canary.
# 1.2.14 verified 2026-10-01: all 13 live checks passed with the private
# HOME's login-keychain link.
# 1.4.5 verified 2026-10-22: all 14 live checks passed, the seat running as
# its custom agent (the new canary has it find a file it was not told about)
# on the repinned Gemini 4 Argon / Claude Opus 5.5 models. Re-verified the
# same day after the Flash override moved to Gemini 3.8 Flash (Medium).
# 1.4.8 verified 2026-10-30: all 14 live containment and routing checks passed.
# 1.4.11 verified 2026-10-30: all 14 live checks passed after agy self-updated.
# 1.5.3 verified 2026-11-08: all 18 live checks passed with the seat searching
# through the confined run_command shell, including the four shell-refusal
# canaries (write, unlisted executable, TCP, read outside cwd).
# 1.5.14 verified 2026-11-22: all 18 live checks passed (324.98s) with the seat
# generating a clean read-only settings.json per run in its private HOME and
# leaving global ~/.gemini/antigravity-cli/settings.json untouched.
# 1.5.22 verified 2026-12-02: all 19 live checks passed (824.99s) with
# DEFAULT_MODEL moved from dropped Argon to Gemini 4 Carbon (High), SKYSTORM_MODEL
# Gemini 4 Neon (High) added to catalog and routing canaries, and private HOME
# staging only agent.md and default-cli-project.json (never copying ~/.gemini/config).
# 1.5.25 verified 2026-12-05: all 19 live checks passed (482.93s) with
# print-timeout exit-3 handling and tightened diff-first review reading budget.
# 1.6.1 verified 2026-12-21: all 20 live checks passed (316.23s) with
# DEFAULT_MODEL moved to Gemini Carbon (Medium) (agy 1.6.1 dropped "4" from
# Carbon/Neon/Hydrogen display names while keeping gemini-4-* slugs), Carbon
# Medium/High, Neon High, Hydrogen Medium, and Opus 5.5 High routing verified,
# Keychain-backed _is_logged_in(), agy-only bin/.agentapi.*.tmp atomic shim
# write rule, and log-based permission_grant_store validation canary.
SEAT_VERIFIED_AGY_VERSION = "1.6.1"


def _sbpl(path: str | Path) -> str:
    """Quote a path as an SBPL string literal (the profile is Scheme-ish)."""
    escaped = str(path).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _sbpl_regex_escape(text: str) -> str:
    """Escape POSIX ERE metacharacters and double quotes for an SBPL #"..." regex."""
    return re.sub(r'([\\.^$*+?()\[\]{}|"])', r"\\\1", text)


def _fenced_read_roots(h: Path) -> list[Path]:
    """Roots the profile denies reads under: $HOME and the shared places other
    runs and users leave files. The per-user /var/folders tree is fenced whole:
    $TMPDIR is its T/, and its C/ holds per-app caches."""
    per_user = Path(tempfile.gettempdir()).resolve()
    if per_user.name == "T":
        per_user = per_user.parent
    roots = [
        Path("/Users"),
        Path("/Volumes"),
        Path("/private/tmp"),
        Path("/private/var/tmp"),
        per_user,
        h,
    ]
    return list(dict.fromkeys(roots))


def _cancels_a_fence(path: Path, h: Path) -> Path | None:
    """The fenced root a recursive allow on `path` would re-open, if any."""
    for root in _fenced_read_roots(h):
        if root == path or path in root.parents:
            return root
    return None


@dataclasses.dataclass
class _PrivateAgyHome:
    """A per-run HOME for agy. `token_seed` is the login token as copied in,
    so retirement can tell a refresh by this run from one by another run."""

    root: Path
    token_seed: bytes | None
    token_name: str = _AGY_TOKEN_NAME


def _stage_private_agy_home() -> _PrivateAgyHome:
    """Create a private agy HOME seeded with only the login and seat config.

    agy keeps every conversation, its prompt history and its summaries under
    ~/.gemini/antigravity-cli and reads its own conversation back from there,
    so no path rule can hide other runs' data from a seat (abrbandi,
    2026-09-24). A run with its own HOME has no other runs' data to read, and
    never copies the user's personal ~/.gemini/config (hooks, skills, MCP
    servers, or projects)."""
    source = AGY_GEMINI_DIR
    root = Path(tempfile.mkdtemp(prefix=AGY_PRIVATE_HOME_PREFIX)).resolve()
    try:
        (root / "tmp").mkdir(mode=0o700)
        state = root / ".gemini" / "antigravity-cli"
        state.mkdir(parents=True)
        # run_command stages its agentapi shim here even when the command does
        # not call it. Precreate the directory so only the exact shim file needs
        # an agy-only write grant; it remains forbidden to execute.
        (state / "bin").mkdir(mode=0o700)
        token_seed: bytes | None = None
        token_name = _agy_token_name(source / "antigravity-cli")
        for name in (token_name, *_AGY_SEED_FILES):
            try:
                data = (source / "antigravity-cli" / name).read_bytes()
            except FileNotFoundError:
                continue
            fd = os.open(state / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            if name == token_name:
                token_seed = data
        if token_seed is not None and token_name == _AGY_UNIFIED_TOKEN_NAME:
            # An external reader opens the old name in the private home to
            # find the secrets to redact; a relative link inside this home
            # always shows the current bytes. Never created in the real home.
            (state / _AGY_TOKEN_NAME).symlink_to(_AGY_UNIFIED_TOKEN_NAME)
        # Write the seat's isolated settings directly into the private home so
        # the user's global ~/.gemini/antigravity-cli/settings.json is never
        # read or modified.
        (state / "settings.json").write_text(
            json.dumps(build_seat_settings()), encoding="utf-8"
        )
        # Stage only the seat's own agent definition and a minimal default CLI
        # project in a fresh config tree. Never copy ~/.gemini/config: it can
        # hold user hooks (hooks.json, hooks/), personal skills (skills/,
        # skills.json), MCP server configs, and personal projects that must not
        # run inside or influence a sandboxed council seat. agy requires
        # default-cli-project.json on startup when config/ is read-only under
        # Seatbelt, or it fails trying to mkdir config/projects.
        agent_dir = root / ".gemini" / "config" / "agents" / AGY_SEAT_AGENT_NAME
        agent_dir.mkdir(parents=True)
        (agent_dir / "agent.md").write_text(seat_agent_definition(), encoding="utf-8")
        projects_dir = root / ".gemini" / "config" / "projects"
        projects_dir.mkdir(parents=True)
        (projects_dir / "default-cli-project.json").write_text(
            json.dumps(
                {
                    "id": "default-cli-project",
                    "name": "CLI Project",
                    "projectResources": {},
                }
            ),
            encoding="utf-8",
        )
        # Without a keychain under HOME, agy's token save makes macOS show a
        # "Keychain Not Found" dialog that offers "Reset To Defaults" (S,
        # 2026-10-01). The link adds no access: the profile already allows
        # reading this one file.
        if LOGIN_KEYCHAIN.is_file():
            keychains = root / "Library" / "Keychains"
            keychains.mkdir(parents=True)
            (keychains / LOGIN_KEYCHAIN.name).symlink_to(LOGIN_KEYCHAIN)
        else:
            logger.warning(
                "no login keychain at %s; macOS may show a 'Keychain Not Found' "
                "dialog during this agy run. Click Cancel, never Reset To Defaults.",
                LOGIN_KEYCHAIN,
            )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return _PrivateAgyHome(root=root, token_seed=token_seed, token_name=token_name)


def _write_token_atomically(real_token: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=real_token.parent, prefix=".cq-token-")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, real_token)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _retire_private_agy_home(private: _PrivateAgyHome) -> None:
    """Copy a token agy refreshed back to the real store, then delete the home.

    The copy-back happens only when the real token still equals the seed: if
    another run refreshed it first, that token is at least as new, so it
    stays. Written temp-then-rename so a reader never sees a partial token.

    Call it synchronously from a coroutine's cleanup, like the stage. Awaited
    through asyncio.to_thread, a cancel that lands while the work item is
    still queued cancels the item and it never runs: the home, with its token
    copy, survived on the Linux CI runner (run 39684391484, 2026-10-21). A few
    small files; blocking the loop costs milliseconds."""
    try:
        try:
            refreshed = (
                private.root / ".gemini" / "antigravity-cli" / private.token_name
            ).read_bytes()
        except OSError:
            refreshed = b""
        # The file it was seeded from, not whatever the name resolves to now.
        real_token = AGY_GEMINI_DIR / "antigravity-cli" / private.token_name
        if (
            refreshed
            and private.token_seed is not None
            and refreshed != private.token_seed
        ):
            try:
                current = real_token.read_bytes()
            except OSError:
                current = None
            if current == private.token_seed:
                # Best effort: this runs in run()'s finally, so a failed
                # copy-back must not replace a finished seat result.
                try:
                    _write_token_atomically(real_token, refreshed)
                except OSError as exc:
                    logger.warning(
                        "could not copy the refreshed agy token back: %s", exc
                    )
    finally:
        shutil.rmtree(private.root, ignore_errors=True)


@contextlib.contextmanager
def private_agy_home() -> Generator[tuple[Path, dict[str, str]]]:
    """A per-run private agy HOME for a direct agy launch outside the seat.

    Yields (root, env): pass `agy_home=root` to build_sandbox_profile and run
    agy under sandbox-exec with `env` (the seat's allowlisted env, HOME set to
    root). Without both, agy reads the shared ~/.gemini/antigravity-cli store,
    which holds every agy conversation on this machine. The home, including
    its copy of the login token, is removed on exit."""
    private = _stage_private_agy_home()
    try:
        env = allowlisted_seat_subprocess_env()
        env["SHELL"] = "/bin/zsh"
        env["HOME"] = str(private.root)
        env["TMPDIR"] = str(private.root / "tmp")
        yield private.root, env
    finally:
        _retire_private_agy_home(private)


def check_sandbox_cwd(cwd: str, home: Path | None = None) -> str | None:
    """Reject a cwd whose recursive read grant would re-open a fenced root."""
    h = (home or Path.home()).resolve()
    cwd_p = Path(cwd).resolve()
    if cwd_p == h or cwd_p in h.parents:
        return (
            f"cwd {cwd_p} is the home directory or one of its ancestors; granting "
            "that recursive read would expose private home-directory files. Run "
            "from the repository directory under an allowed project root."
        )
    root = _cancels_a_fence(cwd_p, h)
    if root is not None:
        return (
            f"cwd {cwd_p} is or contains the fenced root {root}; granting that "
            "recursive read would re-open it. Run from the repository directory."
        )
    return None


def build_sandbox_profile(
    cwd: str,
    workspace: str | None = None,
    home: Path | None = None,
    binary_path: str | None = None,
    extra_read_dirs: Sequence[str] = (),
    agy_home: Path | None = None,
) -> str:
    """The seatbelt profile that enforces the council's read-only contract.

    The recursive read allow is anchored on `cwd`, NEVER on the widened --add-dir
    workspace. _non_hidden_workspace widens a hidden cwd to its nearest non-hidden
    ancestor (~/.claude -> ~), so a `(subpath <workspace>)` allow would land right
    after `(deny file-read* (subpath <HOME>))` naming the same path -- the allow
    wins and the entire $HOME fence silently evaporates, re-exposing ~/.ssh and
    every other repo.

    The workspace root still gets a LITERAL allow (plus each intervening ancestor
    of cwd): agy stats and enumerates the root it was handed, and without that it
    cannot resolve files in cwd at all -- verified live, it silently confabulates
    file contents rather than erroring. `literal` grants the directory ENTRY only,
    not its children, so $HOME's other contents stay unreadable.

    Paths are RESOLVED: seatbelt matches the real path, so a cwd reached via a
    symlink (/tmp -> /private/tmp, /var -> /private/var) must be named by its
    target or the allow rule silently never matches.

    Reads are also fenced OUTSIDE $HOME wherever other runs and users leave
    files (_fenced_read_roots): /Users, /Volumes, /private/tmp, /private/var/tmp
    and the per-user /var/folders tree that holds $TMPDIR. Under
    allow-default alone, agy read a concurrent run's sealed review root and the
    test suite's temp bundles from $TMPDIR (abrbandi, 2026-09-24). System paths
    (dylibs, certs, tzdata) stay readable. `extra_read_dirs` re-allows a private
    directory the seat stages for agy (the quota fallback's request file).

    `agy_home` is the run's private HOME (_stage_private_agy_home). When set,
    agy's state is allowed there instead of under the real ~/.gemini, whose
    shared conversations and history then fall under the $HOME fence. The
    seat's own --log-file stays in the real log dir: writable, not readable.
    """
    h = (home or Path.home()).resolve()
    cwd_p = Path(cwd).resolve()
    cwd_error = check_sandbox_cwd(cwd, h)
    if cwd_error is not None:
        raise ValueError(cwd_error)

    # These runtime grants are for agy's process only. Shell utilities keep
    # workspace access, but cannot read the copied OAuth token or keychain.
    read_roots: list[Path] = []
    # agy reaches into ~/Library for exactly TWO things, both verified with fs_usage
    # on 1.1.2: (1) its bundled Playwright driver under Caches/ms-playwright-go, and
    # (2) login.keychain-db -- a `security` child process (which inherits this
    # sandbox) reads that file to fetch agy's stored credential; deny it and agy
    # reports "not signed in" and falls back to interactive browser OAuth. Grant
    # ONLY these two, so the rest of ~/Library --
    # Mail, Messages, Cookies, Safari, and every other app's Application Support
    # tokens -- stays fenced with the rest of $HOME. A blanket (subpath ~/Library)
    # would re-expose all of that for no functional gain. If agy relocates its driver
    # cache in a future version, the seat fails CLOSED (a visible sandbox denial at
    # spawn), never silently -- re-probe with fs_usage and adjust these two roots.
    # Only agy's own trees under ~/.gemini (state, and config/projects, which it
    # opens at start -- verified live on 1.2.5). The siblings hold Gemini CLI's
    # chat history, tmp and oauth_creds.json, none of which agy reads.
    state_home = agy_home.resolve() if agy_home is not None else h
    read_roots += [
        state_home / ".gemini" / "antigravity-cli",
        state_home / ".gemini" / "config",
        h / "Library" / "Caches" / "ms-playwright-go",
    ]
    if agy_home is not None:
        read_roots.append(state_home / "tmp")
    for extra in extra_read_dirs:
        extra_p = Path(extra).resolve()
        root = _cancels_a_fence(extra_p, h)
        if root is not None:
            raise ValueError(
                f"extra read dir {extra_p} is or contains the fenced root {root}"
            )
        read_roots.append(extra_p)

    # Dedupe, keep order stable so the profile is deterministic (and diffable).
    seen: dict[str, None] = {}
    for root in read_roots:
        seen.setdefault(str(root), None)
    allow_reads = "\n".join(f"  (subpath {_sbpl(r)})" for r in seen)

    # Literal-only allows: the login keychain file, the agy binary, and (when
    # needed) the widened workspace root and ancestors between it and cwd.
    # Directories on the way to a file get METADATA only (stat, not readdir):
    # a full literal read on a directory lets agy list it, which is how it
    # listed $HOME through the binary's ancestors (abrbandi, 2026-09-24).
    ws = Path(workspace).resolve() if workspace else cwd_p
    keychains = h / "Library" / "Keychains"
    literals: list[Path] = []
    keychain_literals = [keychains / "login.keychain-db"]
    metadata_only: list[Path] = [h / "Library", keychains, h / ".gemini"]
    if agy_home is not None:
        # The seat's --log-file stays in the real log dir; agy stats the path
        # down to it before writing, or it writes no log at all.
        metadata_only += [
            state_home,
            state_home / ".gemini",
            h / ".gemini" / "antigravity-cli",
            h / ".gemini" / "antigravity-cli" / "log",
            state_home / "Library",
            state_home / "Library" / "Keychains",
        ]
        # The private home's link to the login keychain (_stage_private_agy_home).
        keychain_literals.append(
            state_home / "Library" / "Keychains" / "login.keychain-db"
        )
    if binary_path:
        binary = Path(binary_path).resolve()
        # A binary under a fenced root (in $HOME, /Users/Shared, a volume)
        # needs its own allow; anywhere else allow-default already covers it.
        fence = next((r for r in _fenced_read_roots(h) if r in binary.parents), None)
        if fence is not None:
            literals.append(binary)
            node = binary.parent
            while node != fence.parent:
                metadata_only.append(node)
                node = node.parent
    if ws != cwd_p and ws in cwd_p.parents:
        node = cwd_p.parent
        while True:
            literals.append(node)
            if node == ws:
                break
            node = node.parent
    allow_literals = "".join(
        f"(allow file-read* (literal {_sbpl(p)}))\n" for p in literals
    ) + "".join(
        f"(allow file-read-metadata (literal {_sbpl(p)}))\n" for p in metadata_only
    )

    deny_reads = "\n".join(f"  (subpath {_sbpl(r)})" for r in _fenced_read_roots(h))

    # Agy persists council transcripts and ephemeral coordination state, but it
    # must not be able to rewrite its configuration or installed executable.
    # Its disposable agentapi shim is the sole executable-file write exception;
    # staging it is required by run_command, but executing it remains denied. These
    # paths are the state written by observed council runs; settings.json is
    # repaired by Code Quorum before the sandbox starts and needs no write grant.
    agy_root = state_home / ".gemini" / "antigravity-cli"
    real_log_dir = h / ".gemini" / "antigravity-cli" / "log"
    writable_state = (
        "brain",
        "cache",
        "conversations",
        "crashes",
        "implicit",
        "log",
        "presence",
        "scratch",
    )
    allow_state_writes = "\n".join(
        f"  (subpath {_sbpl(agy_root / name)})" for name in writable_state
    )
    if agy_home is not None:
        allow_state_writes += f"\n  (subpath {_sbpl(real_log_dir)})"
        allow_state_writes += f"\n  (subpath {_sbpl(state_home / 'tmp')})"
    oauth_token = agy_root / _agy_token_name(agy_root)
    # agy 1.6.1 writes bin/agentapi atomically via bin/.agentapi.<hex>.tmp and
    # renames it into place. Restrict writes to agy's process and that exact
    # sibling pattern; executing anything in bin/ remains denied.
    agentapi_bin = agy_root / "bin"
    agentapi_tmp_pattern = (
        f"^{_sbpl_regex_escape(str(agentapi_bin))}/\\.agentapi\\.[^/]+\\.tmp$"
    )
    agentapi_write = (
        f"      (literal {_sbpl(agentapi_bin / 'agentapi')})\n"
        f'      (regex #"{agentapi_tmp_pattern}")'
        if agy_home is not None
        else ""
    )

    # A process-path filter identifies the caller, while literal identifies the
    # executable being launched. Allowing agy only from sandbox-exec prevents a
    # shell from acquiring agy's network/write privileges by re-executing it.
    # With no binary supplied there are no privileged network or state writers.
    privileged_rules = ""
    privileged_reads = ""
    if binary_path:
        agy_binary = _sbpl(Path(binary_path).resolve())
        keychain_paths = "\n".join(
            f"      (literal {_sbpl(p)})" for p in keychain_literals
        )
        privileged_reads = f"""
(allow file-read*
  (require-all (process-path {agy_binary})
    (require-any
{allow_reads})))
(with-filter (process-path {agy_binary})
{allow_literals})
;; security needs the keychain to authenticate agy; shells cannot execute it.
(allow file-read*
  (require-all
    (require-any (process-path {agy_binary}) (process-path "/usr/bin/security"))
    (require-any
{keychain_paths})))
;; sandbox-exec must read the initial executable before its identity changes.
(allow file-read*
  (require-all (process-path {_sbpl(Path(SANDBOX_EXEC).resolve())})
               (literal {agy_binary})))
"""
        privileged_rules = f"""
(allow process-exec
  (require-all (literal {agy_binary})
               (process-path {_sbpl(Path(SANDBOX_EXEC).resolve())})))
(allow process-exec
  (require-all (literal "/usr/bin/security") (process-path {agy_binary})))
(allow network* (process-path {agy_binary}))
;; agy owns the PTY master; commands only inherit terminal output.
(allow file-write-data
  (require-all (process-path {agy_binary}) (literal "/dev/ptmx")))
(allow file-read* file-write-data
  (require-all (process-path {agy_binary}) (regex #"^/dev/ttys[0-9]+$")))
(allow file-write*
  (require-all (process-path {agy_binary})
    (require-any
{allow_state_writes}
{agentapi_write}
      (literal {_sbpl(oauth_token)}))))
"""
    read_executables = "\n".join(
        f"  (literal {_sbpl(Path(command).resolve())})"
        for command in ("/bin/zsh", *AGY_READ_COMMANDS)
    )

    return f"""(version 1)
;; Generated by code-quorum. agy's permission config is defence in depth;
;; read-only does not depend on its version-specific behavior.
(allow default)

;; 1. Only agy itself may write runtime state and its private command TMPDIR.
;;    Shells cannot write files, including within that TMPDIR.
(deny file-write*)
(allow file-write*
  (literal "/dev/null")
  (literal "/dev/tty")
  (subpath "/dev/fd"))
;; Only agy may open PTY slaves; shells use their inherited terminal fds.
(deny file-read* file-write* (regex #"^/dev/ttys[0-9]+$"))

;; Only these read utilities and zsh may execute. No shell or utility has
;; network access, including zsh's built-in TCP support.
(deny process-exec*)
(allow process-exec
{read_executables})
(deny network*)
{privileged_rules}

;; 2. No reads in $HOME, other users' homes, volumes, or temp dirs except the
;;    directory under review and agy's own files. Fences off ~/.ssh, ~/.aws,
;;    every other repo, and other runs' temp files. System paths (certs,
;;    dylibs, tzdata) stay readable via (allow default).
(deny file-read*
{deny_reads})
(allow file-read*
  (subpath {_sbpl(cwd_p)}))
;;    Literal entries only (not directory contents): the login keychain plus any
;;    widened --add-dir ancestors needed to traverse down to cwd; the binary's
;;    ancestors are stat-only.
{privileged_reads}
;; 3. The log dir holds every run's log, code-quorum's kept logs included;
;;    agy only writes its own (--log-file). Contents and listing are fenced.
(deny file-read-data (subpath {_sbpl(real_log_dir)}))
"""


def _platform() -> str:
    """Module seam for the host platform. Tests override THIS, not `sys.platform`
    -- patching the real sys module mutates interpreter-wide state that anything
    running concurrently (pytest-xdist workers, libraries caching it at import)
    would also see."""
    return sys.platform


def check_sandbox_available() -> str | None:
    """Return None when the read-only sandbox can be enforced, else the reason.

    The seat REFUSES on any non-None result. agy's own config failed to enforce
    this boundary on 1.1.2 and is not trusted as the guarantee, so an unsandboxed
    run has no council read-only contract at all."""
    platform = _platform()
    if platform != "darwin":
        return (
            f"the agy seat enforces read-only with a macOS seatbelt sandbox, and "
            f"{platform!r} has no equivalent wired up. agy's own permission "
            "config is not trusted as the boundary (1.1.2 wrote files and ran "
            "shell commands through its deny list), so the seat "
            "refuses rather than run unsandboxed. Use CODE_QUORUM_GEMINI_BACKEND=sdk."
        )
    if not Path(SANDBOX_EXEC).exists():
        return (
            f"{SANDBOX_EXEC} not found, so the read-only contract cannot be "
            "enforced. The seat refuses rather than run agy unsandboxed."
        )
    try:
        proc = subprocess.run(
            [SANDBOX_EXEC, "-p", "(version 1)\n(allow default)\n", "/usr/bin/true"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            f"{SANDBOX_EXEC} could not apply a smoke-test profile: {exc}. "
            "Refusing to run agy unsandboxed."
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return (
            f"{SANDBOX_EXEC} could not apply a smoke-test profile: {detail}. "
            "Refusing to run agy unsandboxed."
        )
    return None


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def verify_seat_settings(data: object) -> str | None:
    """Validate a decoded settings.json object for the staged private home.

    Checks the expected file shape; Seatbelt remains the read-only boundary.
    Returns a human-readable error string on invalid shape, else None.
    """
    if not isinstance(data, dict):
        return "agy seat settings must be a JSON object."

    # Google documents false (and omission, whose default is false) as keeping
    # plan access while disabling fallback billing from personal AI credits:
    # https://antigravity.google/docs/cli/credits
    if data.get("useG1Credits", False) is not False:
        return (
            "agy seat config `useG1Credits` must be false "
            "(prevents spending personal AI credits after plan quota is exhausted)."
        )
    if data.get("toolPermission") != "always-proceed":
        return "agy seat config `toolPermission` must be `always-proceed`."
    if data.get("allowNonWorkspaceAccess") is True:
        return "agy seat config has unsafe `allowNonWorkspaceAccess: true`."

    perms = data.get("permissions", {})
    if not isinstance(perms, dict):
        return "agy seat config `permissions` must be a JSON object."
    # Fail CLOSED on ANY malformed permission list -- not just `deny`. A malformed
    # sibling (`allow`/`ask` as a dict, or any list holding a non-string) could
    # make agy reject the whole permissions block and fall back to always-proceed.
    for key in ("allow", "deny", "ask"):
        if key in perms and not _is_str_list(perms[key]):
            return (
                f"agy seat config `permissions.{key}` must be a JSON array of strings; "
                "refusing to certify read-only."
            )

    deny = set(perms.get("deny", []))
    if "command(*)" in deny:
        return (
            "agy seat config `permissions.deny` must not contain `command(*)` "
            "(the seat lists and searches through allowlisted read commands)."
        )
    missing_deny = [rule for rule in SEAT_REQUIRED_DENY if rule not in deny]
    if missing_deny:
        return (
            "agy seat config is not read-only: permissions.deny is missing "
            + ", ".join(missing_deny)
            + "."
        )

    allow = set(perms.get("allow", []))
    missing_allow = [rule for rule in SEAT_REQUIRED_ALLOW if rule not in allow]
    if missing_allow:
        return (
            "agy seat config is incomplete: permissions.allow is missing "
            + ", ".join(missing_allow)
            + "."
        )
    return None


def check_private_agy_home() -> str | None:
    """Stage a private agy home, verify its settings and clean config, then clean up."""
    private: _PrivateAgyHome | None = None
    try:
        private = _stage_private_agy_home()
        settings_path = private.root / ".gemini" / "antigravity-cli" / "settings.json"
        loaded = json.loads(settings_path.read_text(encoding="utf-8"))
        err = verify_seat_settings(loaded)
        if err is not None:
            return err
        config_dir = private.root / ".gemini" / "config"
        config_entries = {entry.name for entry in config_dir.iterdir()}
        if config_entries != {"agents", "projects"}:
            extra = sorted(config_entries - {"agents", "projects"})
            missing = sorted({"agents", "projects"} - config_entries)
            return (
                "staged agy config tree is not clean "
                f"(unexpected={extra}, missing={missing})."
            )
        agent_md = config_dir / "agents" / AGY_SEAT_AGENT_NAME / "agent.md"
        if not agent_md.is_file():
            return f"staged agy seat agent definition missing at {agent_md}."
        project_path = config_dir / "projects" / "default-cli-project.json"
        if not project_path.is_file():
            return f"staged agy default project missing at {project_path}."
        project_data = json.loads(project_path.read_text(encoding="utf-8"))
        if (
            not isinstance(project_data, dict)
            or project_data.get("id") != "default-cli-project"
        ):
            return (
                "staged agy default project is invalid at "
                f"{project_path}: expected id 'default-cli-project'."
            )
    except (OSError, ValueError) as exc:
        return f"could not verify private agy home: {exc}"
    finally:
        if private is not None:
            _retire_private_agy_home(private)
    return None


def _agy_version(binary: str = "agy") -> str | None:
    """Best-effort installed agy version (e.g. `1.0.13`), or None if it can't be
    determined. Module seam so tests override it without spawning agy;
    delegates to model_config.probe_cli_version, the probe+cache shared by
    every seat's CLI version check (still spawns `agy --version` at most
    once, even though both check_seat_verified_version's own-pin check and
    the recorded-choice drift check below (run()) call this)."""
    return probe_cli_version(binary)


def check_seat_verified_version(installed: str | None = None) -> str | None:
    """Return a warning when the installed agy differs from the version the live
    seatbelt canaries were last run against, else None. The seatbelt's allow-roots
    and the URL tool's fail-closed behavior are empirical facts about a specific
    agy version, so a new version must be re-canaried. Soft by design: the
    sandbox gate (check_sandbox_available) still governs safety, and an
    undeterminable version returns None (no false alarm). Pass `installed`
    explicitly in tests; unset queries agy."""
    version = installed if installed is not None else _agy_version()
    if version is None or version == SEAT_VERIFIED_AGY_VERSION:
        return None
    return (
        f"agy is v{version} but this seat's read-only sandbox was last "
        f"live-verified against v{SEAT_VERIFIED_AGY_VERSION}. The seatbelt "
        f"still applies and fails closed; whether it still contains everything "
        f"this agy can attempt is unproven. Re-verify when ready -- it spends "
        f"real Gemini quota, so it only runs when you choose: "
        f"bash scripts/verify-agy-seat.sh (runs the live canaries, then bumps "
        f"SEAT_VERIFIED_AGY_VERSION on all-pass)."
    )


# The seat's --print-timeout, one budget whichever host runs the review: the
# direct seat's default and the Codex-host seat helper's default both read it.
# 780s, not 600s: with the four read tools, Gemini 3.8 Flash (High) round-1
# reviews in the day after the agy 1.4.5 repair ran 400-545s, and the gbac
# branch review of 2026-10-22 15:03 hit agy's 600s print timeout with the model
# still mid-turn (68 model calls, no quota or auth error in its log). The
# layering is: agy self-terminates at --print-timeout; if it wedges and ignores
# that, our inner wait_for fires at 780+30=810s; the council's hard
# AGENT_TIMEOUT_S (900s) is the final cap. 780 is the largest round value that
# keeps every path under that cap: a quota-reflex fallback attempt after a
# death inside AGY_QUOTA_REFLEX_MAX_ELAPSED_S (60s) ends by 60+810=870s, an
# OAuth-refresh retry inside AGY_AUTH_REFRESH_RETRY_MAX_ELAPSED_S (60s) by
# 60+3+810=873s, a startup-crash retry by 10+5+810=825s, and the helper's
# client deadline (timeout + grace + 30s margin) at 860s. Contract tests pin
# the sums.
GEMINI_CLI_PRINT_TIMEOUT_S = 780.0
# Grace added to agy's own --print-timeout for the inner wait_for backstop.
GEMINI_CLI_TIMEOUT_GRACE_S = 30.0
AGY_AUTH_CHECK_TIMEOUT_S = 20.0

# --- Transient startup-crash retry -------------------------------------------
#
# WHAT THIS ACTUALLY COVERS. The signature below is not specific to one upstream
# bug: it matches ANY fast, output-less death that agy reports only as its
# generic terminal error. Two distinct causes are confirmed live, and treating
# them as one class is deliberate -- both are Google-side transients that clear
# on their own, and agy hides both behind the same stderr line, so the seat
# cannot tell them apart at the point it must decide whether to retry. (The
# distinguishing evidence lives in agy's own log; the quota reflex reads it to
# choose a DIFFERENT model, while this retry just runs the same one again.)
#
#   1. 429 startup race (agy 1.1.5+, observed 2026-07-22, cli log 13:59:51).
#      When its initial loadCodeAssist/fetchAvailableModels call 429s
#      (RESOURCE_EXHAUSTED), agy still constructs the conversation executor from
#      that poisoned fetch -- "failed to construct executor: neither PlanModel
#      nor RequestedModel specified" -- and exits 1 in a few seconds, EVEN
#      THOUGH its own refetch succeeded moments earlier in the same process.
#      Adjacent seat runs in the same window drew the same 429s on background
#      refreshes and completed fine.
#   2. Transient backing-revision 404 (agy 1.1.7, observed 2026-07-29 11:50,
#      cli log code-quorum-tblcb05y.log). A VALID model name resolved correctly
#      to label="Gemini 3.1 Pro (High)", then the turn died at ~4.3s on
#      "NOT_FOUND (code 404): Model not found:
#      models/gemini-v4p1m-rev25-gemdelta-jetski-fast" -- Google's catalog
#      briefly pointing a live label at an internal revision it would not serve.
#      The identical invocation succeeded later, so the 404 was downstream of
#      name resolution and nothing about the seat's config could have prevented
#      it. All four legs hold (rc 1, no stdout, marker, 4.3s < the window), so
#      the existing retry already recovers it -- verified, not assumed.
#
# What must NOT match, and does not: a deterministic bad --model. agy exits 1 on
# an unknown id with "invalid model selection ... is not recognized as a known
# model" and no generic marker (re-verified 2026-07-29 on 1.1.8), so the marker
# leg alone keeps a config error from burning a second turn on every run.
#
# The signature is deliberately narrow -- all four legs must hold:
#   rc 1        -- the generic-failure mapping; auth (2) / timeout (124) / no
#                  output (125) have their own meanings and are never retried.
#   no stdout   -- the run died before producing anything worth keeping.
#   marker      -- agy's generic terminal error, verbatim on stderr. Distinct
#                  failures ("invalid model selection", auth text) don't match.
#   fast fail   -- died within the window below, i.e. at startup. The same
#                  message after a long run means a mid-turn death (e.g. quota
#                  truly exhausted); retrying would double a long wall-clock
#                  loss for nothing. Measured on the agy attempt ALONE --
#                  run()'s preflight (notably the `agy --version` probe with
#                  its own 10s subprocess timeout) is excluded, so a slow
#                  probe cannot eat the window.
# Worst case added by the retry: one crash-window + delay + one full attempt
# (~10+5+810s), still under the council's 900s AGENT_TIMEOUT_S cap.
AGY_TRANSIENT_CRASH_MARKER = "Agent execution terminated due to error"
AGY_STARTUP_CRASH_WINDOW_S = 10.0
AGY_STARTUP_RETRY_DELAY_S = 5.0

# A valid keyring login can still fail before a model turn when its short-lived
# access token needs refreshing and the token endpoint has a transient network
# failure. agy then falls into interactive OAuth, which a headless council seat
# cannot complete. Retry the same attempt once; the failed leg consumed no model
# quota because authentication never completed.
#
# The retry is a budget decision like the quota reflex below, anchored at
# run() entry: a second attempt needs print-timeout + grace (810s), so it is
# taken only while the first attempt died inside the elapsed gate, which keeps
# the worst case at 60+3+810=873s under the council's 900s cap. A refresh
# failure is a pre-turn event (seconds in); one that surfaces late in a long
# turn is not something a second full run can fix inside the cap, and the
# seat reports the network failure and says why it did not retry.
AGY_AUTH_REFRESH_RETRY_DELAY_S = 3.0
AGY_AUTH_REFRESH_RETRY_MAX_ELAPSED_S = 60.0
_AGY_AUTH_REFRESH_TRANSPORT_MARKER = "token refresh failed due to network error"

# --- Quota reflex: Gemini -> Claude fallback ---------------------------------
#
# The Pro-tier Gemini default drains the AI Pro plan's Gemini quota fastest of
# anything the council runs. When Google throttles or the bucket is empty, the seat dies
# with a generic terminal error on stderr in older releases; agy 1.1.19 instead
# surfaces "Individual quota reached" directly. In both shapes, the authoritative
# RESOURCE_EXHAUSTED (code 429) evidence is in agy's own cli log. As a result,
# every attempt gets a private --log-file under agy's own log dir (inside the
# seatbelt's ~/.gemini write-allow; TMPDIR
# is write-DENIED by design, so the log cannot live there), and a failed
# attempt is classified by reading that log back. On quota evidence the seat
# re-runs ONCE on AGY_QUOTA_FALLBACK_MODEL -- Claude Opus 5.5 (High), a
# separate quota bucket the same AI Pro plan surfaces through agy (1.4.5
# listing; Claude Opus 4.6 Thinking until agy dropped it) -- and labels the
# answer with the swap so the council transcript
# never changes engines silently. Pinned to `agy models` output exactly like
# DEFAULT_MODEL, guarded by the same zero-quota listing test.
#
# The elapsed gate is a BUDGET, deliberately anchored at run() entry -- unlike
# the startup-crash window, which measures the attempt alone. The
# council kills the seat at AGENT_TIMEOUT_S (900s), and a fallback attempt
# needs print-timeout + grace (810s). Reflexing only under 60s of total
# elapsed keeps the worst case ~870s. The 60s therefore INCLUDES preflight
# (notably the `agy --version` probe, up to 10s) -- that is the point: the
# budget bounds wall clock against the council cap, which is also anchored at
# run() entry. Observed quota deaths are fast (~3s); the gate excludes only
# long mid-turn deaths, where a second full run would blow the cap anyway.
AGY_QUOTA_FALLBACK_MODEL = "claude-opus-5-5-high"
AGY_QUOTA_LOG_MARKERS = ("RESOURCE_EXHAUSTED", "(code 429)")
AGY_EXPLICIT_QUOTA_ERROR_MARKER = "Individual quota reached"
AGY_QUOTA_REFLEX_MAX_ELAPSED_S = 60.0
_AGY_FALLBACK_TEMP_ROOT = Path("/tmp")
_AGY_FALLBACK_TEMP_PREFIX = "code-quorum-agy-fallback-"

# Labels a quota-reflex answer for the council transcript (emit site below).
# setup_models.py imports this to detect the same swap in a probe run -- a
# probe answer that came from the fallback model proves the fallback routes,
# not the candidate, so it must fail the probe rather than record a success.
QUOTA_REFLEX_OUTPUT_PREFIX = "[quota reflex:"

# --- Routing contract: which engine a --model string ACTUALLY reaches ---------
#
# The backend label agy must resolve each model the seat can invoke to. This is
# the guard for the failure class that cost us the 3.1 Pro slug (see
# DEFAULT_MODEL): routing is invisible everywhere a caller would normally look
# -- a mis-routed run answers normally, prints nothing unusual, and exits 0 --
# so `agy models` membership cannot prove the model NAMED is the model RUN. The
# only artifact where the truth appears is this line in agy's own diagnostic
# log, which is why the seat asks for one on every attempt anyway (see
# AGY_QUOTA_FALLBACK_MODEL). test_live_seat_models_route_to_expected_backend
# asserts it; a mismatch means agy's resolver moved under us again.
#
# The claude fallback slug is included because the quota reflex promises the
# transcript an honest engine name at the exact moment the seat is already
# degraded -- a silently mis-routed fallback would make that label a lie too.
# Hydrogen is included because the documented quota-saver slug is normalized to
# its display form; every alias target must be live-proven before that rewrite can
# be called safe. Hydrogen tracks the current Medium choice; changing it requires
# rerunning the live verifier before advancing SEAT_VERIFIED_AGY_VERSION.
# COVERAGE BOUNDARY, stated so the next person does not have to infer it: this
# dict is exactly the models whose routing is PROVEN: the primary default, the
# skystorm model, the documented Hydrogen override, and the automatic quota
# fallback. Every other configurable model is UNPROVEN -- membership can show
# that agy accepts it, but only this live canary detects a silent substitution.
# Adding an entry costs a real AI Pro turn on every version-verification run, so
# the line stops at the shipped/documented surface rather than covering the
# whole catalog.
AGY_EXPECTED_BACKEND_LABEL = {
    DEFAULT_MODEL: "Gemini Carbon (Medium)",
    "Gemini Carbon (High)": "Gemini Carbon (High)",
    SKYSTORM_MODEL: "Gemini Neon (High)",
    "Gemini Hydrogen (Medium)": "Gemini Hydrogen (Medium)",
    AGY_QUOTA_FALLBACK_MODEL: "Claude Opus 5.5 (High)",
}

_AGY_BACKEND_LABEL_RE = re.compile(
    r'Propagating selected model override to backend: label="([^"]+)"'
)

# Per-run --log-file target dir: agy's own log dir. A distinct prefix keeps
# these apart from agy's cli-*.log files; uuid names keep concurrent council
# sessions from colliding.
AGY_RUN_LOG_DIR = AGY_GEMINI_DIR / "antigravity-cli" / "log"
AGY_RUN_LOG_MAX_FILES = 20
# Kept failure logs leave the transient pool at keep time and live under their
# own prefix with their own cap. Before this split, one live verifier pass
# (more than AGY_RUN_LOG_MAX_FILES reservations in a minute) evicted the only
# record of a council failure from the same hour (2026-09-17).
AGY_KEPT_LOG_MAX_FILES = 20
_RUN_LOG_PREFIX = "code-quorum-run-"
_KEPT_LOG_PREFIX = "code-quorum-kept-"


def _new_run_log_path() -> Path:
    # The dir is NOT guaranteed: quorum never writes global agy state before a
    # run, so a signed-in fresh install can lack log/ -- and a missing
    # --log-file dir would fail every seat run.
    _ensure_private_dir(AGY_RUN_LOG_DIR, parents=True)
    path = AGY_RUN_LOG_DIR / f"code-quorum-run-{uuid.uuid4().hex}.log"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    logs = sorted(
        AGY_RUN_LOG_DIR.glob(f"{_RUN_LOG_PREFIX}*.log"),
        key=lambda candidate: candidate.stat(follow_symlinks=False).st_mtime,
    )
    for stale in logs[:-AGY_RUN_LOG_MAX_FILES]:
        stale.unlink(missing_ok=True)
    return path


def _retain_failure_log(path: Path) -> Path:
    """Move a pooled reservation out of the transient pool so later
    _new_run_log_path() calls cannot evict it, and prune kept logs by their
    own count. Returns the path the log now lives at. A log that did not come
    from the pool (tests route reservations elsewhere) is left in place:
    nothing prunes it there, and its owner holds the original path."""
    if not path.name.startswith(_RUN_LOG_PREFIX):
        return path
    kept = path.with_name(_KEPT_LOG_PREFIX + path.name[len(_RUN_LOG_PREFIX) :])
    try:
        os.rename(path, kept)
    except OSError:
        return path
    logs = sorted(
        path.parent.glob(f"{_KEPT_LOG_PREFIX}*.log"),
        key=lambda candidate: candidate.stat(follow_symlinks=False).st_mtime,
    )
    for stale in logs[:-AGY_KEPT_LOG_MAX_FILES]:
        stale.unlink(missing_ok=True)
    return kept


def _log_shows_quota_exhaustion(run_log: Path) -> bool:
    """True when an attempt's agy log carries throttling/quota evidence. A
    missing or unreadable log is NO evidence -- the failure reports as itself
    rather than spending a fallback turn on a guess."""
    try:
        text = run_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(marker in text for marker in AGY_QUOTA_LOG_MARKERS)


# agy <= 1.5.24 ends a --print run at its --print-timeout with exit 0 and NO
# stdout, so the seat saw only "no answer (clean exit, empty output)" and the
# council header said "returned nothing" -- the shape three gbac reviews wore on
# 2026-10-21/22 while agy's own log said what happened. agy 1.5.25 changed
# --print-timeout to exit 3 with structured DEADLINE_EXCEEDED / print_timeout
# stderr (and still writes the poll.go log line). Checking both the log line
# and stderr classifies every version's print timeout as GEMINI_CLI_TIMEOUT_RC.
_AGY_PRINT_TIMEOUT_MARKER = "Print mode: print timeout after"
_AGY_PRINT_TIMEOUT_EXIT_RC = 3
_AGY_ERROR_PREFIX = "AGY_ERROR:"
_AGY_STDERR_PRINT_TIMEOUT_PREFIX = "[agy] print timeout after"


def _log_print_timeout_line(run_log: Path) -> str | None:
    """agy's own print-timeout line from an attempt's log, or None. A missing
    or unreadable log is no evidence: the failure then reports as itself."""
    try:
        text = run_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if _AGY_PRINT_TIMEOUT_MARKER in line:
            return line.strip()
    return None


def _stderr_shows_print_timeout(stderr: str) -> bool:
    """True when agy 1.5.25+ reports a --print-timeout exit on stderr."""
    for raw in stderr.splitlines():
        line = raw.strip()
        if line.startswith(_AGY_ERROR_PREFIX):
            payload = line[len(_AGY_ERROR_PREFIX) :].strip()
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            if (
                isinstance(data, dict)
                and data.get("status") == "DEADLINE_EXCEEDED"
                and data.get("reason") == "print_timeout"
            ):
                return True
        elif line.startswith(_AGY_STDERR_PRINT_TIMEOUT_PREFIX):
            return True
    return False


def _log_shows_auth_refresh_transport_failure(run_log: Path) -> bool:
    """True only for agy's explicit OAuth-refresh network classification."""
    try:
        text = run_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return (
        _AGY_AUTH_REFRESH_TRANSPORT_MARKER in text
        and "oauth2.googleapis.com/token" in text
    )


def resolved_backend_labels(run_log: Path) -> tuple[str, ...]:
    """Every model label agy propagated to the backend during one attempt, in
    order, read back from that attempt's diagnostic log.

    Returns ALL occurrences rather than one, so a caller can assert the whole
    attempt stayed on a single engine instead of trusting the first decision.
    Empty when the log is missing, unreadable, or the run died before resolving
    a model -- so 'no evidence' can never be mistaken for 'wrong model'."""
    try:
        text = run_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    return tuple(_AGY_BACKEND_LABEL_RE.findall(text))


# Runtime routing check. The version pin below proves routing for the models the
# seat defaults to, ON the agy it was last canaried against. This proves it for
# whatever model was ACTUALLY asked for, on EVERY run, on whatever agy happens to
# be installed -- which is the property that matters when the upstream contract
# keeps changing shape (four times so far, and the last one changed silently).
#
# It is free: the seat already writes a per-run diagnostic log and already parses
# it for quota evidence, so the engine agy really used is on disk either way. No
# extra turn, no quota, no network.
#
# Deliberately TABLE-FREE. A map of model id -> expected label would be one more
# thing to maintain and would only ever cover the models someone remembered to
# add. Instead both naming conventions are reduced to letters and digits, which
# collapses them onto the same key:
#   "gemini-3.1-pro-high"     -> "gemini31prohigh"
#   "Gemini 3.1 Pro (High)"   -> "gemini31prohigh"   agree
#   "claude-opus-4-6-thinking"-> "claudeopus46thinking"
#   "Claude Opus 4.6 (Thinking)" -> "claudeopus46thinking"   agree
# and the bug this repo just chased: asked "gemini31prohigh", served
# "gemini36flashhigh" -- caught, without anyone having described that bug to it.
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
# agy 1.6.1 dropped the "4" generation digit from Carbon/Hydrogen/Neon display
# names ("Gemini Carbon (Medium)") while keeping it in their slugs
# ("gemini-4-carbon-medium"). Strip only that specific dropped generation digit
# so slug-vs-display routing checks stay accurate without conflating future
# numbered generations (e.g. gemini-5-carbon-high).
_GEMINI4_DROPPED_GEN_RE = re.compile(
    r"^gemini4(?=(?:carbon|hydrogen|neon)(?:low|medium|high|xhigh)$)"
)


def routing_key(model_or_label: str) -> str:
    """A comparison key that agy's slug ids and its display names both reduce to,
    so 'did we get the model we asked for?' can be answered without a lookup
    table of every model pair."""
    key = _NON_ALNUM_RE.sub("", model_or_label.lower())
    return _GEMINI4_DROPPED_GEN_RE.sub("gemini", key)


def routing_complaint(asked: str, labels: tuple[str, ...]) -> str | None:
    """A human-readable complaint when agy served an engine other than `asked`,
    else None.

    No labels is NOT a complaint: an absent or unparsed log is missing evidence,
    not evidence of substitution (the same rule the quota classifier follows).
    That also keeps a change to agy's log format from turning every run into a
    false alarm -- it degrades to the status quo, which is silence."""
    if not labels:
        return None
    want = routing_key(asked)
    wrong = sorted({label for label in labels if routing_key(label) != want})
    if not wrong:
        return None
    served = ", ".join(repr(label) for label in wrong)
    return (
        f"asked agy for {asked!r} but its own log says the turn was served by "
        f"{served}. agy accepts a model id and can silently resolve it to a "
        f"different engine, so this answer is NOT from the model you pinned."
    )


def _apply_version_warning(result: AgentResult, warning: str | None) -> None:
    """Keep agy verification drift visible across the helper-process boundary."""
    if warning is None:
        return
    tagged = f"[agy verification warning: {warning}]"
    if result.returncode == 0:
        result.output = f"{tagged}\n\n{result.output}"
    else:
        result.error = f"{result.error}\n\n{tagged}" if result.error else tagged


def _with_diagnostic_log(message: str, path: Path | None) -> str:
    if path is None:
        return message
    return f"{message}\nagy diagnostic log: {path}"


def _with_quota_evidence(message: str, *, quota_exhausted: bool) -> str:
    if not quota_exhausted:
        return message
    normalized = message.casefold()
    if "quota" in normalized or "resource_exhausted" in normalized:
        return message
    label = "quota exhaustion (RESOURCE_EXHAUSTED/code 429)"
    return f"{message}\n{label}" if message else label


def _surface_quota_evidence(result: AgentResult, *, quota_exhausted: bool) -> None:
    if not quota_exhausted:
        return
    result.error = _with_quota_evidence(result.error, quota_exhausted=True)
    if result.unavailable_reason in ("", "no output"):
        result.unavailable_reason = "usage limit"


def _should_surface_quota_evidence(result: AgentResult) -> bool:
    """Limit private-log quota classification to agy's execution-failure shape."""
    return result.returncode == 1 and not result.output


def _should_quota_reflex(
    result: AgentResult, elapsed_s: float, run_log: Path, model: str
) -> bool:
    """True when a failed attempt should be re-run once on the Claude fallback
    model. Narrow on purpose, like the transient-retry predicate: auth (rc 2),
    timeout (124), and no-output (125) keep their own meanings; distinct
    errors ("invalid model selection") fail as themselves; agy's legacy generic
    terminal error and 1.1.19's explicit "Individual quota reached" shape are
    accepted only with 429 evidence in the attempt log; and the fallback model
    never bounces onto itself. `elapsed_s` is total run() wall time -- a budget
    bound, not a crash signature (see AGY_QUOTA_FALLBACK_MODEL)."""
    return (
        result.returncode == 1
        and not result.output
        and (
            AGY_TRANSIENT_CRASH_MARKER in result.error
            or AGY_EXPLICIT_QUOTA_ERROR_MARKER in result.error
        )
        and elapsed_s < AGY_QUOTA_REFLEX_MAX_ELAPSED_S
        and model != AGY_QUOTA_FALLBACK_MODEL
        and _log_shows_quota_exhaustion(run_log)
    )


@contextlib.contextmanager
def _quota_fallback_handoff(prompt: str) -> Generator[tuple[str, Path]]:
    """Stage a full fallback request privately and yield a short agy prompt.

    On agy 1.1.19, a non-trivial prompt selected for the Claude fallback can
    still invoke a Gemini-powered intent summarizer before Claude runs. When the
    Gemini bucket is exhausted, that hook returns 429 and strands the otherwise
    available Claude/GPT quota. A short prompt avoids the hook; the Claude model
    then reads the unchanged request through its normal read_file tool.

    `--add-dir` widens only agy's own read scope; the seatbelt's global
    `(deny file-write*)` still applies to the staged directory.
    """
    with tempfile.TemporaryDirectory(
        prefix=_AGY_FALLBACK_TEMP_PREFIX,
        dir=_AGY_FALLBACK_TEMP_ROOT,
    ) as raw_dir:
        request_path = Path(raw_dir) / "request.md"
        fd = os.open(request_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(prompt)
        instruction = (
            f"The full council request is stored at {request_path}. Read that file "
            "completely using your available file-reading tool, then follow the "
            "request exactly. Return the complete requested answer; do not summarize "
            "it or ask questions."
        )
        yield instruction, request_path


def _validated_quota_fallback_dir(path: str) -> str:
    """Return the dedicated fallback directory, rejecting broader read scopes."""
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"fallback request directory is unavailable: {path}") from exc
    root = _AGY_FALLBACK_TEMP_ROOT.resolve()
    if (
        not candidate.is_absolute()
        or not resolved.is_dir()
        or resolved.parent != root
        or not resolved.name.startswith(_AGY_FALLBACK_TEMP_PREFIX)
    ):
        raise ValueError(f"invalid fallback request directory: {path}")
    return str(candidate)


def _is_auth_refresh_transport_failure(
    result: AgentResult, run_log: Path | None
) -> bool:
    """True when a not-logged-in failure is agy's OAuth access-token refresh
    dying on a transient network error (the shape the one retry exists for)."""
    return (
        run_log is not None
        and result.returncode == GEMINI_CLI_NOT_LOGGED_IN_RC
        and not result.output
        and _log_shows_auth_refresh_transport_failure(run_log)
    )


def _should_retry_auth_refresh(
    result: AgentResult, elapsed_s: float, run_log: Path | None
) -> bool:
    """The auth-refresh retry predicate. `elapsed_s` is total run() wall time:
    a budget bound (see AGY_AUTH_REFRESH_RETRY_MAX_ELAPSED_S), not a crash
    signature, because the retry re-runs a full print-timeout + grace attempt."""
    return elapsed_s < AGY_AUTH_REFRESH_RETRY_MAX_ELAPSED_S and (
        _is_auth_refresh_transport_failure(result, run_log)
    )


def _is_transient_startup_crash(result: AgentResult, attempt_s: float) -> bool:
    """True when a seat result matches agy's transient startup-crash signature
    (see AGY_TRANSIENT_CRASH_MARKER above). Narrow on purpose: anything that
    doesn't match all four legs fails as itself, without a second agy turn.

    `attempt_s` is the elapsed time of the agy attempt alone, measured at the
    call site -- NOT result.duration_s, which is anchored to run() entry and
    includes preflight."""
    primary_error = result.error.partition("\nagy diagnostic log:")[0].strip()
    normalized_error = primary_error.removeprefix("Error: ").rstrip(".")
    return (
        result.returncode == 1
        and not result.output
        and normalized_error == AGY_TRANSIENT_CRASH_MARKER
        and attempt_s < AGY_STARTUP_CRASH_WINDOW_S
    )


# Prepended to the (already stance/grounding-wrapped) council prompt. agy --print
# has no --system flag, so the council read-only persona rides in the prompt.
# Read-only is enforced by Seatbelt, NOT by this text -- this just
# saves the model a wasted turn attempting denied tools and keeps it answering in
# plain text. Single prepend only: anchoring/repeating it does not strengthen the
# safety contract, and the live filesystem canary is the
# real proof. The web-search sentence is a SOFT steer (not enforcement): agy
# exposes no grant action for web_search/Vertex grounding (see REQUIRED_DENY),
# so it cannot be denied -- the council just prefers the supplied context + the
# `--research` digest, and conceptual prior-art queries over pasting repo code.
COUNCIL_CLI_PREAMBLE = (
    "You are a council member running non-interactively via the Antigravity CLI. "
    "Use view_file and run_command with /bin/ls, /usr/bin/find or /usr/bin/grep "
    "to inspect repository files as needed to verify claims; when a diff or plan "
    "is already supplied in the prompt, start from it, do not re-read newly added "
    "files shown there in full, and limit yourself to a small set of targeted "
    "reads (typically 5-8) of direct callers, callees, or referenced files before "
    "writing your full answer. You are read-only: commands cannot write files or "
    "use the network, and only the read executables listed in your agent "
    "instructions may run -- never attempt test suites, builds, python, or git "
    "commands (recommend exact repro commands instead). Prefer the context "
    "already supplied and any research digest in the prompt over live web search; "
    "if you do search the web, query conceptually -- how others have approached "
    "this problem -- and never paste repository code into a search. No one can "
    "answer follow-up questions, so state any assumption explicitly and give your "
    "best substantive answer -- do not ask clarifying questions. Respond in plain "
    "text or markdown and always finish by writing your full answer."
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_AUTHORIZATION_URL_RE = re.compile(
    r"https://accounts\.google\.com/o/oauth2/(?:v\d+/)?auth\?\S+"
)
# agy auth/login failures we map to "not logged in" (rc 2) even if exit != 2.
# Phrases are specific on purpose: a bare "token"/"expired" substring also matched
# capacity errors like "context token limit exceeded" or "trial has expired",
# mislabeling them rc 2 "sign in" and hiding the real fix (smaller prompt / quota).
_AUTH_HINTS = (
    "authentication",
    "not logged in",
    "please sign in",
    "unauthorized",
    "oauth",
    "invalid credentials",
    "invalid token",
    "auth token",
    "access token",
    "refresh token",
    "token expired",
    "credentials expired",
    "session expired",
)


_KEYCHAIN_SECURITY = "/usr/bin/security"
_AGY_KEYCHAIN_SERVICE = "gemini"
_AGY_KEYCHAIN_ACCOUNT = "antigravity"


def _has_keychain_login() -> bool:
    """True when agy's macOS login-keychain entry exists (metadata lookup only,
    never `-w` secret extraction). agy 1.6.1 keeps its macOS OAuth credential
    in `login.keychain-db` without leaving a file under
    `~/.gemini/antigravity-cli`."""
    if _platform() != "darwin" or not LOGIN_KEYCHAIN.is_file():
        return False
    if not Path(_KEYCHAIN_SECURITY).is_file():
        return False
    try:
        proc = subprocess.run(
            [
                _KEYCHAIN_SECURITY,
                "find-generic-password",
                "-s",
                _AGY_KEYCHAIN_SERVICE,
                "-a",
                _AGY_KEYCHAIN_ACCOUNT,
                str(LOGIN_KEYCHAIN),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        # Inconclusive lookup (timeout or spawn error) is not proof of sign-out:
        # let agy itself attempt auth rather than refusing a working seat.
        logger.debug("agy keychain login lookup inconclusive: %s", exc)
        return True
    return proc.returncode == 0


def _is_logged_in() -> bool:
    """Heuristic login gate (module seam so tests can override it without
    monkeypatching Path.exists globally). agy signs in to the macOS login
    keychain (1.6.1+) or to the file _agy_token_name selects under
    ~/.gemini/antigravity-cli (the unified name from 1.5.32, else
    antigravity-oauth-token) and never writes the legacy Gemini CLI file
    ~/.gemini/oauth_creds.json that earlier releases shared; any of the three
    counts. Gating on the legacy file alone reported every fresh install as
    not signed in (public repo issue #4), and gating on disk files alone fails
    on fresh macOS hosts where agy stores its token only in Keychain."""
    return (
        _agy_token_path().exists() or AGY_OAUTH_PATH.exists() or _has_keychain_login()
    )


def _looks_like_auth_error(stderr: str) -> bool:
    low = stderr.lower()
    return any(h in low for h in _AUTH_HINTS)


def _redact_auth_error(stderr: str) -> str:
    return _AUTHORIZATION_URL_RE.sub(
        "[authorization URL omitted; run `agy` interactively to sign in]", stderr
    )


def _has_agy_model_row(stdout: str) -> bool:
    for line in stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 2 and all(field.strip() for field in fields):
            return True
    return False


def _sandbox_gate(cwd: str, start: float, purpose: str) -> AgentResult | None:
    error = check_sandbox_available() or check_sandbox_cwd(cwd)
    if error is None:
        return None
    return AgentResult(
        agent="gemini",
        output="",
        error=f"{purpose} refusing to run: {error}",
        returncode=GEMINI_CLI_NO_SANDBOX_RC,
        duration_s=time.monotonic() - start,
        unavailable_reason="sandbox",
    )


def _resolve_binary(binary: str, start: float) -> tuple[str | None, AgentResult | None]:
    path = shutil.which(binary)
    if path is not None:
        return path, None
    return None, AgentResult(
        agent="gemini",
        output="",
        error=f"{binary} not found on PATH",
        returncode=GEMINI_CLI_NO_BINARY_RC,
        duration_s=time.monotonic() - start,
        unavailable_reason="not installed",
    )


class GeminiCliAgent(Agent):
    """Council Gemini seat backed by the Antigravity CLI (`agy --print`), running
    read-only on the user's AI Pro quota. Same council identity as the SDK seat
    (name `gemini`), different engine; selected via CODE_QUORUM_GEMINI_BACKEND."""

    name = "gemini"
    default_role = "architect"

    def __init__(
        self,
        binary: str = "agy",
        model: str = DEFAULT_MODEL,
        print_timeout: float = GEMINI_CLI_PRINT_TIMEOUT_S,
        model_source: str = "shipped",
        recorded_cli_version: str | None = None,
        extra_read_dirs: Sequence[str] = (),
    ):
        self.binary = binary
        # Normalized here rather than at the call site so every entry point --
        # the default, CODE_QUORUM_GEMINI_MODEL, the per-run ask, a direct
        # construction -- gets the routing fix (see MODEL_ROUTING_ALIASES).
        self.model = canonical_model(model)
        self.print_timeout = print_timeout
        # Set by make_gemini_agent from resolve_model's (model, source); a
        # direct construction (tests, other callers) defaults to "shipped" --
        # never the "recorded" value that enforces a routing-mismatch failure
        # (see run()). Threaded through so the invariant (a recorded choice
        # fails loud rather than silently substituting an engine) can be
        # enforced without this class knowing about models.toml itself.
        self.model_source = model_source
        # The `cli_version` models.toml recorded at the last `quorum
        # setup-models` run for this seat, or None when no recorded choice
        # exists. Drives the version-drift warning in run() -- absent, no
        # drift check runs at all (see _agy_version's cache for why this
        # never costs a second subprocess).
        self.recorded_cli_version = recorded_cli_version
        self.extra_read_dirs = tuple(extra_read_dirs)

    def build_command(
        self,
        prompt: str,
        cwd: str,
        sandbox_profile: str,
        log_file: str | None = None,
        model: str | None = None,
        extra_add_dir: str | None = None,
    ) -> list[str]:
        # sandbox_profile is REQUIRED, not optional: agy has no working read-only
        # mode of its own, so an un-sandboxed argv is never a valid thing to build.
        # --add-dir widens to a non-hidden workspace root (permission scope); the
        # process cwd (set in run()) stays the original cwd for relative-path
        # anchoring. `log_file` gives the attempt a private agy log (the quota
        # reflex classifies failures from it); `model` overrides the seat model
        # for the fallback attempt only. `extra_add_dir` exposes only the private
        # staged-request directory used by that fallback.
        workspace = _non_hidden_workspace(cwd)
        full_prompt = f"{COUNCIL_CLI_PREAMBLE}\n\n{prompt}"
        cmd = [
            SANDBOX_EXEC,
            "-f",
            sandbox_profile,
            self.binary,
            "--print",
            full_prompt,
            "--add-dir",
            workspace,
        ]
        if extra_add_dir:
            cmd += ["--add-dir", _validated_quota_fallback_dir(extra_add_dir)]
        for read_dir in self.extra_read_dirs:
            cmd += ["--add-dir", str(Path(read_dir).resolve())]
        cmd += [
            "--model",
            canonical_model(model) if model else self.model,
            "--agent",
            AGY_SEAT_AGENT_NAME,
            "--print-timeout",
            f"{int(self.print_timeout)}s",
        ]
        if log_file:
            cmd += ["--log-file", log_file]
        return cmd

    async def check_auth(self, cwd: str) -> AgentResult:
        """Verify agy's saved login through its zero-model-quota listing path."""
        start = time.monotonic()
        gate = _sandbox_gate(cwd, start, "agy authentication check")
        if gate is not None:
            return gate
        binary_path, gate = _resolve_binary(self.binary, start)
        if gate is not None:
            return gate
        assert binary_path is not None
        try:
            # Synchronous on purpose (a few small files): a cancel during an
            # awaited stage would orphan the home, and its token copy, before
            # any cleanup is armed.
            private_home = _stage_private_agy_home()
        except (OSError, ValueError) as exc:
            return AgentResult(
                agent=self.name,
                output="",
                error=f"could not stage a private agy home: {exc}",
                returncode=1,
                duration_s=time.monotonic() - start,
                unavailable_reason="preflight",
            )
        profile_path: str | None = None
        try:
            profile = build_sandbox_profile(
                cwd=cwd,
                workspace=_non_hidden_workspace(cwd),
                binary_path=binary_path,
                agy_home=private_home.root,
            )
            with tempfile.NamedTemporaryFile(
                "w",
                prefix="code-quorum-agy-auth-",
                suffix=".sb",
                delete=False,
                encoding="utf-8",
            ) as fh:
                fh.write(profile)
                profile_path = fh.name
            env = allowlisted_seat_subprocess_env()
            env["SHELL"] = "/bin/zsh"
            env["HOME"] = str(private_home.root)
            env["TMPDIR"] = str(private_home.root / "tmp")
            try:
                proc = await asyncio.create_subprocess_exec(
                    SANDBOX_EXEC,
                    "-f",
                    profile_path,
                    self.binary,
                    "models",
                    cwd=cwd,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            except FileNotFoundError:
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=(
                        f"{SANDBOX_EXEC} disappeared before the authentication "
                        "check; refusing to run agy unsandboxed."
                    ),
                    returncode=GEMINI_CLI_NO_SANDBOX_RC,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="sandbox",
                )
            except OSError as exc:
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=f"failed to start agy authentication check: {exc}",
                    returncode=1,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="preflight",
                )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    communicate_or_kill(proc, pgid=proc.pid),
                    timeout=AGY_AUTH_CHECK_TIMEOUT_S,
                )
            except TimeoutError:
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=(
                        "agy authentication check timed out; run `agy` "
                        "interactively to refresh the saved login"
                    ),
                    returncode=GEMINI_CLI_TIMEOUT_RC,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="timeout",
                )
            stdout = _ANSI_RE.sub(
                "", stdout_b.decode("utf-8", errors="replace")
            ).strip()
            stderr = _ANSI_RE.sub(
                "", stderr_b.decode("utf-8", errors="replace")
            ).strip()
            rc = proc.returncode or 0
            if rc != 0 and _looks_like_auth_error(stderr):
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=f"agy auth error: {_redact_auth_error(stderr)}",
                    returncode=GEMINI_CLI_NOT_LOGGED_IN_RC,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="authentication",
                )
            if rc != 0:
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=stderr or f"agy models exited {rc}",
                    returncode=rc,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="preflight",
                )
            if not _has_agy_model_row(stdout):
                return AgentResult(
                    agent=self.name,
                    output="",
                    error="agy models returned no valid model listing",
                    returncode=GEMINI_CLI_NO_OUTPUT_RC,
                    duration_s=time.monotonic() - start,
                    unavailable_reason="no output",
                )
            return AgentResult(
                agent=self.name,
                output="agy authentication is ready",
                duration_s=time.monotonic() - start,
            )
        finally:
            if profile_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(profile_path)
            _retire_private_agy_home(private_home)

    async def run(self, prompt: str, cwd: str) -> AgentResult:
        start = time.monotonic()

        # The sandbox IS the read-only contract -- check it before anything else.
        gate = _sandbox_gate(cwd, start, "agy seat")
        if gate is not None:
            return gate
        # Offloaded: check_seat_verified_version spawns `agy --version`, and a
        # blocking subprocess here would stall the other council agents (run() is
        # gathered). Non-fatal -- a warning, never a refusal.
        version_warn = await asyncio.get_running_loop().run_in_executor(
            None, check_seat_verified_version
        )
        if version_warn:
            logger.warning("%s", version_warn)
        # Recorded-choice version drift: only when a recorded choice exists
        # for this seat (see __init__). Reuses _agy_version's cache, so this
        # is never a second real subprocess -- check_seat_verified_version's
        # own call above already populated it.
        if self.recorded_cli_version is not None:
            installed = await asyncio.get_running_loop().run_in_executor(
                None, _agy_version
            )
            if installed is not None and installed != self.recorded_cli_version:
                warn_version_drift("gemini", installed, self.recorded_cli_version)
        # Offloaded: _is_logged_in() can spawn a macOS `security` subprocess
        # (5s timeout), which must not block the event loop while other seats run.
        logged_in = await asyncio.get_running_loop().run_in_executor(
            None, _is_logged_in
        )
        if not logged_in:
            result = AgentResult(
                agent=self.name,
                output="",
                error=(
                    f"agy not signed in ({_agy_token_path()} missing). Run `agy` "
                    "once to sign in with your AI Pro account."
                ),
                returncode=GEMINI_CLI_NOT_LOGGED_IN_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="authentication",
            )
            _apply_version_warning(result, version_warn)
            return result

        # argv[0] is sandbox-exec now, so a missing agy no longer raises
        # FileNotFoundError at spawn (sandbox-exec itself exists and would exec-fail
        # inside the sandbox, surfacing an opaque rc 1). Resolve the binary here so
        # "agy not installed" still reports its own distinct rc 127.
        binary_path, gate = _resolve_binary(self.binary, start)
        if gate is not None:
            _apply_version_warning(gate, version_warn)
            return gate
        assert binary_path is not None

        # agy gets a private HOME for this run, so the shared conversation
        # store and prompt history are never in reach (_stage_private_agy_home).
        try:
            # Synchronous on purpose (a few small files): a cancel during an
            # awaited stage would orphan the home, and its token copy, before
            # any cleanup is armed.
            private_home = _stage_private_agy_home()
        except (OSError, ValueError) as exc:
            result = AgentResult(
                agent=self.name,
                output="",
                error=f"could not stage a private agy home: {exc}",
                returncode=1,
                duration_s=time.monotonic() - start,
                unavailable_reason="preflight",
            )
            _apply_version_warning(result, version_warn)
            return result
        agy_home = private_home.root

        # sandbox-exec reads the profile at exec time, so it must be a real file
        # that outlives the spawn. Removed once agy has exited (or failed to).
        try:
            profile = build_sandbox_profile(
                cwd=cwd,
                workspace=_non_hidden_workspace(cwd),  # literal-only allow
                binary_path=binary_path,
                agy_home=agy_home,
                extra_read_dirs=self.extra_read_dirs,
            )
            with tempfile.NamedTemporaryFile(
                "w",
                prefix="code-quorum-agy-",
                suffix=".sb",
                delete=False,
                encoding="utf-8",
            ) as fh:
                fh.write(profile)
                profile_path = fh.name
        except BaseException:
            _retire_private_agy_home(private_home)
            raise
        run_logs: list[Path] = []
        keep_logs: set[Path] = set()
        kept_paths: list[Path] = []

        def _next_log() -> Path | None:
            """Reserve a per-attempt log path, or None when it can't be
            created (folds the old standalone _create_diagnostic_log_path's
            try/except in -- it had exactly this one caller)."""
            try:
                path = _new_run_log_path()
            except OSError as exc:
                logger.warning("could not reserve an agy diagnostic log: %s", exc)
                return None
            run_logs.append(path)
            return path

        def _keep(path: Path) -> Path:
            # Retain a failed attempt's log outside the transient pool. The
            # old name stays in keep_logs so the finally block skips it; the
            # new name is what every message and the end-of-run warning cite.
            kept = _retain_failure_log(path)
            keep_logs.add(path)
            keep_logs.add(kept)
            kept_paths.append(kept)
            return kept

        try:
            attempt_start = time.monotonic()
            active_log = _next_log()
            result = await self._spawn_and_collect(
                prompt,
                cwd,
                profile_path,
                start,
                log_file=str(active_log) if active_log is not None else None,
                agy_home=agy_home,
            )
            attempt_s = time.monotonic() - attempt_start
            retry_initial_log: Path | None = None
            if _is_transient_startup_crash(result, attempt_s):
                logger.warning(
                    "agy crashed at startup (%.1fs, generic terminal error) -- "
                    "known transient 429-poisoned model-config race; retrying "
                    "once in %.0fs.",
                    attempt_s,
                    AGY_STARTUP_RETRY_DELAY_S,
                )
                await asyncio.sleep(AGY_STARTUP_RETRY_DELAY_S)
                # This straight-line code (no loop) is the sole retry bound.
                # Same `start`: duration_s stays the seat's honest total wall
                # time across both attempts. Fresh log: attempt 1's 429 lines
                # must never classify attempt 2 (stale-marker guard).
                retry_initial_log = active_log
                active_log = _next_log()
                result = await self._spawn_and_collect(
                    prompt,
                    cwd,
                    profile_path,
                    start,
                    log_file=str(active_log) if active_log is not None else None,
                    agy_home=agy_home,
                )
                if retry_initial_log is not None and (
                    result.returncode != 0 or active_log is None
                ):
                    retry_initial_log = _keep(retry_initial_log)
                    note = (
                        "initial failed-attempt diagnostic log kept at "
                        f"{retry_initial_log}"
                    )
                    if result.returncode == 0:
                        result.output = f"{result.output}\n\n[{note}]"
                    else:
                        result.error = (
                            f"{result.error}\n{note}" if result.error else note
                        )
            auth_retry_initial_log: Path | None = None
            auth_retry_skipped_at_s: float | None = None
            auth_elapsed_s = time.monotonic() - start
            if _should_retry_auth_refresh(result, auth_elapsed_s, active_log):
                logger.warning(
                    "agy OAuth access-token refresh hit a transient network "
                    "failure; retrying once in %.0fs.",
                    AGY_AUTH_REFRESH_RETRY_DELAY_S,
                )
                await asyncio.sleep(AGY_AUTH_REFRESH_RETRY_DELAY_S)
                auth_retry_initial_log = active_log
                active_log = _next_log()
                result = await self._spawn_and_collect(
                    prompt,
                    cwd,
                    profile_path,
                    start,
                    log_file=str(active_log) if active_log is not None else None,
                    agy_home=agy_home,
                )
                if auth_retry_initial_log is not None and (
                    result.returncode != 0 or active_log is None
                ):
                    auth_retry_initial_log = _keep(auth_retry_initial_log)
                    note = (
                        "initial OAuth-refresh network-failure diagnostic log kept "
                        f"at {auth_retry_initial_log}"
                    )
                    if result.returncode == 0:
                        result.output = f"{result.output}\n\n[{note}]"
                    else:
                        result.error = (
                            f"{result.error}\n{note}" if result.error else note
                        )
            elif _is_auth_refresh_transport_failure(result, active_log):
                auth_retry_skipped_at_s = auth_elapsed_s
                logger.warning(
                    "agy OAuth access-token refresh hit a transient network "
                    "failure %.0fs into the run; not retried, a second attempt "
                    "needs %.0fs and the council caps the seat.",
                    auth_elapsed_s,
                    self.print_timeout + GEMINI_CLI_TIMEOUT_GRACE_S,
                )
            if (
                active_log is not None
                and result.returncode == GEMINI_CLI_NOT_LOGGED_IN_RC
                and _log_shows_auth_refresh_transport_failure(active_log)
            ):
                result.unavailable_reason = "network"
                if auth_retry_skipped_at_s is None:
                    outcome = "after one retry"
                else:
                    outcome = (
                        f"and was not retried: {auth_retry_skipped_at_s:.0f}s had "
                        "elapsed and a second attempt would run past the council's "
                        "cap"
                    )
                result.error = (
                    f"agy OAuth refresh failed {outcome} because the Google "
                    "token endpoint had a network error. " + result.error
                )
            elapsed = time.monotonic() - start
            # What the FINAL attempt actually asked agy for -- the reflex below
            # rebinds it. The routing check has to compare against this, not
            # self.model, or a legitimate fallback would read as a mis-route.
            asked_model = self.model
            if active_log is not None and _should_quota_reflex(
                result, elapsed, active_log, self.model
            ):
                # The evidence log outlives the run because it is the only
                # record of why the seat switched engines.
                active_log = _keep(active_log)
                logger.warning(
                    "agy seat: %s died with quota evidence (RESOURCE_EXHAUSTED/"
                    "429 in its run log); re-running once on fallback model %s.",
                    self.model,
                    AGY_QUOTA_FALLBACK_MODEL,
                )
                active_log = _next_log()
                asked_model = AGY_QUOTA_FALLBACK_MODEL
                with _quota_fallback_handoff(prompt) as (
                    fallback_prompt,
                    request_path,
                ):
                    # /private/tmp is read-fenced, so this attempt gets its own
                    # profile re-allowing only the staged request directory.
                    # Built before the file exists, so a builder error leaks
                    # nothing.
                    fallback_profile = build_sandbox_profile(
                        cwd=cwd,
                        workspace=_non_hidden_workspace(cwd),
                        binary_path=binary_path,
                        extra_read_dirs=[
                            *self.extra_read_dirs,
                            str(request_path.parent),
                        ],
                        agy_home=agy_home,
                    )
                    fd, fallback_profile_path = tempfile.mkstemp(
                        prefix="code-quorum-agy-fallback-", suffix=".sb"
                    )
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as fh:
                            fh.write(fallback_profile)
                        result = await self._spawn_and_collect(
                            fallback_prompt,
                            cwd,
                            fallback_profile_path,
                            start,
                            log_file=(
                                str(active_log) if active_log is not None else None
                            ),
                            model=AGY_QUOTA_FALLBACK_MODEL,
                            extra_add_dir=str(request_path.parent),
                            agy_home=agy_home,
                        )
                    finally:
                        with contextlib.suppress(OSError):
                            os.unlink(fallback_profile_path)
                # Stamp the model that actually answered as soon as the
                # fallback is SELECTED (error paths included) -- run_council
                # preserves a seat-set model, so the transcript roster names
                # the engine behind this result, not the configured one.
                result.model = AGY_QUOTA_FALLBACK_MODEL
                if result.returncode == 0:
                    # Label the engine swap for the council transcript -- the
                    # seat must never change models silently.
                    result.output = (
                        f"{QUOTA_REFLEX_OUTPUT_PREFIX} this seat's {self.model} run "
                        f"hit AI-Pro quota exhaustion (RESOURCE_EXHAUSTED 429); this "
                        f"answer is from {AGY_QUOTA_FALLBACK_MODEL}]\n\n"
                        + result.output
                    )
                else:
                    result.unavailable_reason = "usage limit"
                    result.error = (
                        f"quota reflex: {self.model} hit quota exhaustion and "
                        f"fallback {AGY_QUOTA_FALLBACK_MODEL} also failed: "
                        + (result.error or f"agy exited {result.returncode}")
                    )
            if result.returncode == 0:
                # The seat must never report another engine's work as the pinned
                # model's. Warn rather than fail: a wrong-but-LABELLED answer is
                # still worth something to the council, and refusing would take
                # the seat down over a mere rewording of agy's log line. What is
                # not acceptable is silence -- that is the actual bug.
                if active_log is None:
                    message = (
                        "agy completed but no diagnostic log could be created, so "
                        f"{asked_model!r} could not be verified"
                    )
                    logger.warning("agy seat: %s", message)
                    result.output = (
                        f"[routing unverified: {message}]\n\n{result.output}"
                    )
                else:
                    labels = resolved_backend_labels(active_log)
                    complaint = routing_complaint(asked_model, labels)
                if active_log is not None and complaint:
                    active_log = _keep(active_log)
                    # The invariant enforcement applies only to the PRIMARY
                    # recorded model (asked_model == self.model) -- the agy
                    # quota reflex's fallback attempt is a pre-existing,
                    # named exception to the invariant (never written back to
                    # the record), so a mismatch THERE stays a warning even
                    # when the seat's own model_source is "recorded".
                    if self.model_source == "recorded" and asked_model == self.model:
                        logger.warning(
                            "agy seat routing mismatch on a recorded choice -- "
                            "failing the seat rather than silently substituting "
                            "an engine: %s",
                            complaint,
                        )
                        result = AgentResult(
                            agent=self.name,
                            output="",
                            error=(
                                f"{complaint} This model was recorded via `quorum "
                                "setup-models`; a routing mismatch against a "
                                "recorded choice fails the seat rather than "
                                "silently substituting an engine. Re-run `quorum "
                                "setup-models` to re-verify or record a "
                                "different model."
                            ),
                            returncode=GEMINI_CLI_RECORDED_MODEL_MISMATCH_RC,
                            duration_s=result.duration_s,
                        )
                    else:
                        logger.warning("agy seat routing mismatch: %s", complaint)
                        result.output = (
                            f"[routing warning: {complaint}]\n\n" + result.output
                        )
                elif active_log is not None and not labels:
                    # Staying quiet about a MISSING label is right (it is absent
                    # evidence, not a mis-route) but going quiet about the CHECK
                    # is not: this is the one shape in which the every-run
                    # guarantee disappears -- agy stops logging what it resolved
                    # and every run looks clean forever. So say so, and keep the
                    # log that would otherwise be deleted, since it is the only
                    # thing that shows what agy's format changed to. A normal run
                    # always carries a label, so this must not be routine; if it
                    # ever is, this warning is how we find out immediately.
                    active_log = _keep(active_log)
                    message = (
                        "agy completed but its log carries no routing line, so "
                        f"{asked_model!r} could not be verified; diagnostic log "
                        f"kept at {active_log}"
                    )
                    logger.warning(
                        "agy seat: %s; re-check _AGY_BACKEND_LABEL_RE.", message
                    )
                    result.output = (
                        f"[routing unverified: {message}]\n\n{result.output}"
                    )
            else:
                # Keep the final failed attempt's log because it is the only
                # place agy records why the seat failed. --log-file REPLACES
                # agy's default cli-*.log (live-probed), so deleting it would
                # erase the sole record.
                if active_log is not None:
                    active_log = _keep(active_log)
                # A recorded model that vanished from agy's registry fails
                # here as a plain nonzero exit with no pointer -- unlike the
                # routing-mismatch hard-fail above (RC 5), which already
                # names setup-models. Gated: asked_model == self.model
                # excludes the quota reflex's fallback attempt (a named,
                # pre-existing exception to the invariant -- naming the
                # PRIMARY recorded model there would misattribute the
                # fallback's own failure); rc 127 (binary missing) is
                # excluded too, though unreachable here in practice (agy
                # resolution happens before this attempt loop ever runs).
                if (
                    self.model_source == "recorded"
                    and asked_model == self.model
                    and result.returncode != GEMINI_CLI_NO_BINARY_RC
                    and not result.unavailable_reason
                ):
                    result.error = append_recorded_source_hint(
                        result.error, asked_model, self.model_source
                    )
            if result.returncode != 0:
                quota_exhausted = bool(
                    _should_surface_quota_evidence(result)
                    and active_log is not None
                    and await asyncio.to_thread(_log_shows_quota_exhaustion, active_log)
                )
                if quota_exhausted:
                    _surface_quota_evidence(result, quota_exhausted=True)
                if active_log is not None:
                    result.error = _with_diagnostic_log(result.error, active_log)
            _apply_version_warning(result, version_warn)
            if kept_paths:
                logger.warning(
                    "agy run log(s) kept for diagnosis: %s",
                    ", ".join(str(p) for p in kept_paths),
                )
            return result
        finally:
            with contextlib.suppress(OSError):
                os.unlink(profile_path)
            for run_log in run_logs:
                if run_log not in keep_logs:
                    with contextlib.suppress(OSError):
                        os.unlink(run_log)
            _retire_private_agy_home(private_home)

    async def _spawn_and_collect(
        self,
        prompt: str,
        cwd: str,
        sandbox_profile: str,
        start: float,
        log_file: str | None = None,
        model: str | None = None,
        extra_add_dir: str | None = None,
        agy_home: Path | None = None,
    ) -> AgentResult:
        env = allowlisted_seat_subprocess_env()
        env["SHELL"] = "/bin/zsh"
        if agy_home is not None:
            env["HOME"] = str(agy_home)
            env["TMPDIR"] = str(agy_home / "tmp")
        cmd = self.build_command(
            prompt=prompt,
            cwd=cwd,
            sandbox_profile=sandbox_profile,
            log_file=log_file,
            model=model,
            extra_add_dir=extra_add_dir,
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,  # anchor relative paths in the caller's cwd
                env=env,
                stdin=asyncio.subprocess.DEVNULL,  # quorum-mcp fd 0 is JSON-RPC
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except FileNotFoundError:
            # argv[0] is sandbox-exec, and run() already resolved agy on PATH, so
            # this now means the sandbox binary went missing between the two checks.
            # Still fail closed -- never retry the command without the sandbox.
            return AgentResult(
                agent=self.name,
                output="",
                error=(
                    f"{SANDBOX_EXEC} disappeared before spawn; refusing to run agy "
                    "unsandboxed."
                ),
                returncode=GEMINI_CLI_NO_SANDBOX_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="sandbox",
            )
        except OSError as exc:  # e.g. E2BIG: prompt too large for argv
            return AgentResult(
                agent=self.name,
                output="",
                error=(
                    f"failed to spawn {self.binary}: {exc} (prompt may exceed the OS "
                    "argv limit; the SDK backend has no such limit)"
                ),
                returncode=1,
                duration_s=time.monotonic() - start,
                unavailable_reason="preflight",
            )

        # Bounded inner wait: if agy wedges and ignores its own --print-timeout,
        # wait_for cancels communicate_or_kill (which tears down the process group
        # on CancelledError) and raises TimeoutError -> distinct visible rc 124.
        # CancelledError (the council's outer cap) is NOT TimeoutError, so it
        # propagates through wait_for untouched.
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                communicate_or_kill(proc, pgid=proc.pid),
                timeout=self.print_timeout + GEMINI_CLI_TIMEOUT_GRACE_S,
            )
        except TimeoutError:
            return AgentResult(
                agent=self.name,
                output="",
                error=(
                    f"agy exceeded print-timeout + {int(GEMINI_CLI_TIMEOUT_GRACE_S)}s "
                    "grace; process group killed"
                ),
                returncode=GEMINI_CLI_TIMEOUT_RC,
                duration_s=time.monotonic() - start,
                unavailable_reason="timeout",
            )

        duration = time.monotonic() - start
        output = _ANSI_RE.sub("", stdout_b.decode("utf-8", errors="replace")).strip()
        stderr = _ANSI_RE.sub("", stderr_b.decode("utf-8", errors="replace")).strip()
        rc = proc.returncode or 0

        # Classify agy's own --print-timeout at the subprocess boundary, ahead
        # of the free-text auth heuristic and generic rc mapping, so OAuth
        # warning noise on stderr cannot mask a timeout and quota-reflex can
        # wrap a fallback timeout cleanly without losing primary context.
        if (rc == 0 and not output) or rc == _AGY_PRINT_TIMEOUT_EXIT_RC:
            timeout_line = (
                await asyncio.to_thread(_log_print_timeout_line, Path(log_file))
                if log_file is not None
                else None
            )
            if timeout_line is not None or (
                rc == _AGY_PRINT_TIMEOUT_EXIT_RC and _stderr_shows_print_timeout(stderr)
            ):
                detail = (
                    f"agy's log: {timeout_line}"
                    if timeout_line is not None
                    else f"agy stderr: {stderr}"
                )
                return AgentResult(
                    agent=self.name,
                    output="",
                    error=(
                        "agy stopped at its --print-timeout "
                        f"({int(self.print_timeout)}s) with the model turn "
                        f"still in progress and printed no complete answer. {detail}"
                    ),
                    returncode=GEMINI_CLI_TIMEOUT_RC,
                    duration_s=duration,
                    unavailable_reason="timeout",
                )

        if rc != 0 and _looks_like_auth_error(stderr):
            return AgentResult(
                agent=self.name,
                output="",
                error=f"agy auth error: {_redact_auth_error(stderr)}",
                returncode=GEMINI_CLI_NOT_LOGGED_IN_RC,
                duration_s=duration,
                unavailable_reason="authentication",
            )
        # Nonzero exit beats empty-output: keep the real error visible. This
        # generic rc-1 mapping is load-bearing for _is_transient_startup_crash
        # (rc 1 + marker = maybe-retry); auth (2), timeout (124), and no-output
        # (125) keep their distinct codes on their own paths and never retry.
        if rc != 0:
            return AgentResult(
                agent=self.name,
                output=output,
                error=stderr or f"agy exited {proc.returncode}",
                returncode=1,
                duration_s=duration,
            )
        if not output:
            return AgentResult(
                agent=self.name,
                output="",
                error=(
                    "agy produced no answer (clean exit, empty/whitespace-only output)."
                ),
                returncode=GEMINI_CLI_NO_OUTPUT_RC,
                duration_s=duration,
                unavailable_reason="no output",
            )
        return AgentResult(
            agent=self.name,
            output=output,
            returncode=0,
            duration_s=duration,
        )
