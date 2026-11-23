from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "verify_release_install.py"
pytestmark = pytest.mark.skipif(
    not _SCRIPT.exists(),
    reason="release-install verifier is workshop-only",
)

if _SCRIPT.exists():
    _SPEC = importlib.util.spec_from_file_location("verify_release_install", _SCRIPT)
    assert _SPEC is not None and _SPEC.loader is not None
    verifier = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(verifier)

VERSION = "0.0.91"


def _claude(version: str = VERSION, status: str = "✔ enabled") -> str:
    return (
        "Installed plugins:\n\n"
        "  ❯ astral@astral-sh\n"
        "    Version: 0.1.0\n"
        "    Scope: user\n"
        "    Status: ✔ enabled\n\n"
        "  ❯ code-quorum@code-quorum\n"
        f"    Version: {version}\n"
        "    Scope: user\n"
        f"    Status: {status}\n\n"
        "  ❯ code-review@claude-plugins-official\n"
        "    Version: 1.0.1\n"
        "    Scope: user\n"
        "    Status: ✔ enabled\n"
    )


def _codex_list(home: Path, *, source: str | None = None, version: str = VERSION):
    if source is None:
        source = f"{home}/.codex/.tmp/marketplaces/code-quorum/plugins/code-quorum"
    return (
        "Marketplace `openai-bundled`\n"
        f"{home}/.codex/.tmp/bundled-marketplaces/openai-bundled/"
        ".agents/plugins/marketplace.json\n\n"
        "PLUGIN                          STATUS              VERSION  SOURCE\n"
        "codex-app-tools@openai-bundled  installed, enabled  26.1029  /somewhere\n\n"
        "Marketplace `code-quorum`\n"
        f"{home}/.codex/.tmp/marketplaces/code-quorum/.agents/plugins/marketplace.json\n\n"
        "PLUGIN                   STATUS              VERSION  SOURCE\n"
        f"code-quorum@code-quorum  installed, enabled  {version}   {source}\n"
    )


def _marketplaces(home: Path, *, root: str | None = None) -> str:
    if root is None:
        root = f"{home}/.codex/.tmp/marketplaces/code-quorum"
    return (
        "MARKETPLACE             ROOT\n"
        f"personal                {home}\n"
        f"code-quorum             {root}\n"
        f"openai-curated          {home}/.codex/.tmp/plugins\n"
    )


def _helper(version: str = VERSION, *, running: bool = True) -> str:
    return (
        "LaunchAgent installed: yes\n"
        "LaunchAgent state: loaded\n"
        "Spool: /tmp/code-quorum-seat-helper-501\n"
        f"Helper running: {'yes' if running else 'no'}\n"
        "Protocol version: 3\n"
        f"Code Quorum version: {version}\n"
    )


_GITHUB_URL = "https://github.com/sdewell/code-quorum.git"


def _config(path: Path, *, source_type: str = "git", source: str = _GITHUB_URL) -> Path:
    blocks = [
        f'[plugins."code-quorum@code-quorum".mcp_servers.{verifier.MCP_SERVER_NAME}'
        f'.tools.{tool}]\napproval_mode = "approve"\n'
        for tool in verifier.APPROVED_TOOLS
    ]
    blocks.append(
        f"[marketplaces.{verifier.MARKETPLACE_NAME}]\n"
        f'source_type = "{source_type}"\nsource = "{source}"\nref = "main"\n'
    )
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def _fake_run(outputs: dict[tuple[str, ...], str]):
    def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        for known, text in outputs.items():
            if tuple(argv[-len(known) :]) == known:
                return subprocess.CompletedProcess(argv, 0, text, "")
        raise AssertionError(f"unexpected command: {argv}")

    return run


def _outputs(home: Path, **overrides: str) -> dict[tuple[str, ...], str]:
    outputs = {
        ("claude", "plugin", "list"): _claude(),
        ("codex", "plugin", "list"): _codex_list(home),
        ("codex", "plugin", "marketplace", "list"): _marketplaces(home),
        ("seat-helper-status",): _helper(),
    }
    for name, text in overrides.items():
        for key in outputs:
            if "_".join(key).replace("-", "_") == name:
                outputs[key] = text
    return outputs


def _results(
    tmp_path: Path, config_kwargs: dict[str, str] | None = None, **overrides: str
) -> dict[str, bool]:
    home = tmp_path / "home"
    home.mkdir()
    results = verifier.run_checks(
        VERSION,
        run=_fake_run(_outputs(home, **overrides)),
        home=home,
        config=_config(tmp_path / "config.toml", **(config_kwargs or {})),
    )
    return {result.name: result.ok for result in results}


def test_passing_set_passes_every_check(tmp_path: Path) -> None:
    results = _results(tmp_path)

    assert results
    assert all(results.values()), results


def test_claude_disabled_plugin_at_right_version_fails(tmp_path: Path) -> None:
    results = _results(tmp_path, claude_plugin_list=_claude(status="✘ disabled"))

    assert results["claude version"] is False


def test_codex_marketplace_not_from_github_fails(tmp_path: Path) -> None:
    results = _results(tmp_path, {"source_type": "local", "source": "/some/dir"})

    assert results["codex source"] is False
    assert results["codex version"] is True


def test_codex_marketplace_root_outside_github_clone_fails(tmp_path: Path) -> None:
    home = tmp_path / "home"
    local = f"{home}/.local/share/code-quorum/marketplace-0.0.91"
    results = _results(
        tmp_path,
        codex_plugin_marketplace_list=_marketplaces(home, root=local),
    )

    assert results["codex marketplace root"] is False


def test_claude_wrong_version_fails(tmp_path: Path) -> None:
    results = _results(tmp_path, claude_plugin_list=_claude("0.0.90"))

    assert results["claude version"] is False


def test_codex_wrong_version_fails(tmp_path: Path) -> None:
    home = tmp_path / "home"
    results = _results(tmp_path, codex_plugin_list=_codex_list(home, version="0.0.90"))

    assert results["codex version"] is False


def test_helper_not_running_fails(tmp_path: Path) -> None:
    results = _results(tmp_path, seat_helper_status=_helper(running=False))

    assert results["seat helper"] is False


def test_helper_wrong_version_fails(tmp_path: Path) -> None:
    results = _results(tmp_path, seat_helper_status=_helper("0.0.90"))

    assert results["seat helper"] is False


def test_missing_approvals_fail(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")

    results = verifier.run_checks(
        VERSION, run=_fake_run(_outputs(home)), home=home, config=config
    )

    assert {r.name: r.ok for r in results}["approvals"] is False


def test_command_failure_is_a_fail_line_not_a_crash(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "boom")

    results = verifier.run_checks(
        VERSION, run=run, home=home, config=_config(tmp_path / "c.toml")
    )

    config_based = {"approvals", "codex source"}  # read the config, not a command
    assert not any(r.ok for r in results if r.name not in config_based)


def test_main_exit_codes_and_one_line_per_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    config = _config(tmp_path / "config.toml")
    outputs = _outputs(home)

    code = verifier.main(
        [VERSION, "--config", str(config)], run=_fake_run(outputs), home=home
    )
    out = capsys.readouterr().out
    assert code == 0
    lines = out.strip().splitlines()
    assert lines and all(line.startswith("PASS") for line in lines)

    code = verifier.main(
        ["0.0.90", "--config", str(config)], run=_fake_run(outputs), home=home
    )
    out = capsys.readouterr().out
    assert code == 1
    assert any(line.startswith("FAIL") for line in out.splitlines())


def test_main_rejects_a_malformed_version(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        verifier.main(["v0.0.91"], run=_fake_run({}), home=tmp_path)

    assert exc.value.code == 2


def test_run_outside_code_quorum_environment_reports_clean_error() -> None:
    # -S skips site-packages, so `quorum` is not importable.
    result = subprocess.run(
        [sys.executable, "-S", str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "must run inside the code-quorum environment" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr
