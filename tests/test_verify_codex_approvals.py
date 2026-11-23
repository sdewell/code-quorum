from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import build_codex_marketplace as marketplace_builder

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "verify_codex_approvals.py"
pytestmark = pytest.mark.skipif(
    not _SCRIPT.exists(),
    reason="approval verifier is workshop-only",
)

if _SCRIPT.exists():
    _SPEC = importlib.util.spec_from_file_location("verify_codex_approvals", _SCRIPT)
    assert _SPEC is not None and _SPEC.loader is not None
    verifier = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(verifier)


def _config(*, missing: str | None = None) -> str:
    blocks = []
    for tool in verifier.APPROVED_TOOLS:
        if tool == missing:
            continue
        blocks.append(
            "\n".join(
                (
                    '[plugins."code-quorum@code-quorum".mcp_servers.'
                    f"{verifier.MCP_SERVER_NAME}."
                    f"tools.{tool}]",
                    'approval_mode = "approve"',
                )
            )
        )
    return "\n\n".join(blocks) + "\n"


def test_verify_accepts_all_six_approved_tools(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(_config(), encoding="utf-8")

    assert verifier.approval_errors(path) == []


def test_verify_targets_the_distinct_codex_server() -> None:
    assert verifier.MCP_SERVER_NAME == "quorum_codex"
    assert verifier.MCP_SERVER_NAME == marketplace_builder.CODEX_MCP_SERVER_NAME


def test_verify_explains_legacy_namespace_migration(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        _config().replace("mcp_servers.quorum_codex", "mcp_servers.quorum"),
        encoding="utf-8",
    )

    assert verifier.approval_errors(path) == [
        "approval namespace migrated from quorum to quorum_codex; "
        "review and approve the six new tool entries"
    ]


def test_verify_accepts_redacted_codex_0148_schema_fixture() -> None:
    path = _ROOT / "tests" / "fixtures" / "codex" / "code_quorum_approvals.toml"

    assert verifier.approval_errors(path) == []


def test_verify_names_missing_tool(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(_config(missing="q_await"), encoding="utf-8")

    assert verifier.approval_errors(path) == ["q_await: missing"]


def test_verify_reports_non_approved_mode(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        _config().replace('approval_mode = "approve"', 'approval_mode = "prompt"', 1),
        encoding="utf-8",
    )

    assert verifier.approval_errors(path) == [
        "q_plan_start: approval_mode='prompt', expected 'approve'"
    ]


def test_verify_reports_malformed_table(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[plugins."code-quorum@code-quorum"]\nmcp_servers = "bad"\n',
        encoding="utf-8",
    )

    assert verifier.approval_errors(path) == ["mcp_servers: expected table"]


def test_verify_rejects_alternate_code_quorum_identity(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        _config()
        + '\n[plugins."code-quorum@unexpected-marketplace"]\nenabled = true\n',
        encoding="utf-8",
    )

    assert verifier.approval_errors(path) == [
        "unexpected plugin identity: code-quorum@unexpected-marketplace"
    ]


def test_verify_reports_unreadable_config_path(tmp_path: Path) -> None:
    assert verifier.approval_errors(tmp_path) == [f"config unreadable: {tmp_path}"]


def test_verify_expands_tilde_config_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / ".codex" / "config.toml"
    config.parent.mkdir()
    config.write_text(_config(), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))

    assert verifier.approval_errors(Path("~/.codex/config.toml")) == []


def test_run_outside_code_quorum_environment_reports_clean_error() -> None:
    # -S skips site-packages, so `quorum` is not importable -- reproduces
    # running the script with a bare/non-venv interpreter instead of `uv run`.
    # Must fail with a clean instruction on stderr and exit 2, not an opaque
    # ModuleNotFoundError traceback.
    result = subprocess.run(
        [sys.executable, "-S", str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert (
        "verify_codex_approvals.py must run inside the code-quorum environment "
        "being verified. Use that checkout for --directory and this script by "
        "absolute path. "
        f"For this checkout: uv run --directory {_ROOT} python {_SCRIPT}. "
        "For installed-release verification, follow docs/RELEASING.md step 8."
        in result.stderr
    )
    assert "/path/to/stable/code-quorum" not in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


def test_run_against_incompatible_code_quorum_reports_clean_error(
    tmp_path: Path,
) -> None:
    package = tmp_path / "quorum"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "codex_update.py").write_text("APPROVED_TOOLS = ()\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)

    result = subprocess.run(
        [sys.executable, "-S", str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 2
    assert "environment is incompatible with this verifier" in result.stderr
    assert (
        "use a verifier revision compatible with that installed release"
        in result.stderr
    )
    assert "Traceback" not in result.stderr


def test_release_runbook_separates_local_refresh_and_github_verification() -> None:
    releasing = (_ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")
    flat = " ".join(releasing.split())
    local, github = releasing.split("## GitHub-install verification", maxsplit=1)
    verifier_invocations = re.findall(
        r'uv run --no-sync --directory "\$(?:current_runtime|runtime_root)"\s*'
        r'\\?\s*python "\$workshop_root/scripts/verify_codex_approvals\.py"',
        local,
    )

    assert '--project-root "$runtime_root"' in local
    # Claude's cache can appear in its refresh step, but is not a Codex runtime.
    for line in releasing.splitlines():
        if "plugins/cache/code-quorum" in line:
            assert "verify_codex_approvals" not in line
            assert "codex" not in line.lower()
    assert 'codex plugin marketplace add "$marketplace_root"' in local
    github_install = "codex plugin marketplace add sdewell/code-quorum --ref main"
    assert github_install not in local
    assert github_install in github
    assert 'mktemp "$HOME/.codex/config.toml.pre-X.Y.Z.XXXXXXXX"' in local
    assert 'uv sync --directory "$runtime_root"' in local
    assert (
        'marketplace_root="$HOME/.local/share/code-quorum/marketplace-X.Y.Z"' in local
    )
    assert 'runtime_root="$marketplace_root/plugins/code-quorum"' in local
    assert "copy only the six Code Quorum" in flat
    assert "approval blocks from" in releasing
    assert "Code Quorum version" in releasing
    assert "scripts/verify_codex_approvals.py" in releasing
    assert "workshop-only" in releasing
    assert len(verifier_invocations) >= 2
    assert "/path/to/stable/code-quorum" not in releasing
    assert "does not verify installation from GitHub" in flat
    assert "always reads `~/.codex/config.toml`" in flat
    assert 'codex plugin marketplace add "$previous_marketplace"' in local
    assert "true first install" in releasing
    assert "one-time namespace migration" in flat
    assert "approve the six `quorum_codex` tools" in flat
    assert "one workflow cannot prompt for all six approvals" in flat
    assert "configure every entry shown in `SECURITY.md`" in flat
    assert "This section is release step 9." in github
    assert "never deferred or skipped" in " ".join(github.split())
    assert "scripts/verify_release_install.py" in releasing
    assert 'codex plugin marketplace add "$marketplace_root"' in github
    assert "validate_plugin.py \\\n" not in releasing
    assert "claude plugin validate /path/to/export-dry-run-clone --json" in local
    validation = re.search(r"jq -e \\\n\s*'([^']+)'", local)
    assert validation is not None
    known_warning = {
        "path": "root",
        "message": "CLAUDE.md at the plugin root is not loaded as project context",
    }
    for errors, warnings, accepted in (
        ([], [known_warning], True),
        ([], [], False),
        ([], [known_warning, known_warning], False),
        ([], [{**known_warning, "path": "other"}], False),
        ([], [{**known_warning, "message": "unexpected warning"}], False),
        ([{"message": "invalid plugin"}], [known_warning], False),
    ):
        result = subprocess.run(
            ["jq", "-e", validation.group(1)],
            input=json.dumps(
                {
                    "manifest": {"errors": errors, "warnings": []},
                    "contents": [{"errors": [], "warnings": warnings}],
                }
            ),
            capture_output=True,
            text=True,
        )
        assert result.returncode == (0 if accepted else 1), result.stderr
    assert local.index("4. Commit") < local.index("scripts/export_public.py --dry-run")
