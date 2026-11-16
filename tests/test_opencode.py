"""Per-run external artifact reads without shared OpenCode config changes."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
from pathlib import Path

import pytest

from quorum.agents import opencode
from quorum.agents.base import AgentResult


def _action(rules: dict[str, str], path: str) -> str:
    """OpenCode uses the last matching wildcard rule (upstream permission.ts)."""
    return next(
        (
            action
            for pattern, action in reversed(rules.items())
            if fnmatch.fnmatchcase(path, pattern)
        ),
        "ask",
    )


@pytest.mark.asyncio
async def test_external_artifact_grants_are_per_run_and_file_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = tmp_path / "tree"
    cwd.mkdir()
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    shared = sandbox / "shared-config.json"
    shared.write_text("unchanged")
    artifacts = tmp_path / "artifact"
    artifacts.mkdir()
    files = [artifacts / "first.diff", artifacts / "second.diff"]
    for file in files:
        file.write_text("diff")
    seen = {}
    second_seen = asyncio.Event()
    monkeypatch.setattr(opencode, "_DEBUG_DIR", tmp_path / "debug")
    monkeypatch.setattr(opencode, "_resolve_openrouter_key", lambda: "fake-key")
    monkeypatch.setattr(opencode, "_ensure_sandbox_home", lambda **kw: sandbox)

    async def attempt(self, *, cmd, env, sandbox_home, cwd):
        # Reverse the capture order so the isolation assertions cannot rely
        # on thread scheduling in the authentication preflight.
        if self.extra_read_files == (str(files[0]),):
            await asyncio.wait_for(second_seen.wait(), timeout=5)
        seen[self.extra_read_files[0]] = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        if self.extra_read_files == (str(files[1]),):
            second_seen.set()
        await asyncio.sleep(0)
        return AgentResult(agent="opencode", output="ok")

    monkeypatch.setattr(opencode.OpenCodeAgent, "_attempt", attempt)
    seats = [
        opencode.OpenCodeAgent(model="test", extra_read_files=[str(f)]) for f in files
    ]
    results = await asyncio.gather(*(seat.run("read", str(cwd)) for seat in seats))

    assert all(result.returncode == 0 for result in results)
    assert shared.read_text() == "unchanged"
    assert set(seen) == {str(file) for file in files}
    for allowed, other in zip(files, reversed(files), strict=True):
        permission = seen[str(allowed)]["agent"]["council"]["permission"]
        external = permission["external_directory"]
        read = permission["read"]
        assert _action(external, str(allowed.parent / "*")) == "allow"
        assert _action(external, str(tmp_path / "unrelated" / "*")) == "deny"
        assert _action(read, os.path.relpath(allowed, cwd)) == "allow"
        assert _action(read, os.path.relpath(other, cwd)) == "deny"
        assert _action(read, str(allowed)) == "allow"
        assert _action(read, str(other)) == "deny"
        assert _action(read, ".env") == "deny"
        assert _action(read, "subdir/app.env.local") == "deny"
        assert _action(read, ".env.example") == "allow"
        assert _action(read, "README.md") == "allow"
        assert seats[0].extra_read_files == (str(files[0]),)


def test_artifact_overlay_keeps_relay_and_default_env_behavior(tmp_path: Path) -> None:
    artifact = tmp_path / "full.diff"
    artifact.write_text("diff")
    env = opencode._build_subprocess_env(
        tmp_path / "sandbox",
        "fake-key",
        base={},
        relay_base_url="http://127.0.0.1:1234/api/v1",
        cwd=str(tmp_path / "tree"),
        extra_read_files=(str(artifact),),
    )
    content = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert content["provider"]["openrouter"]["options"]["baseURL"] == (
        "http://127.0.0.1:1234/api/v1"
    )
    assert "agent" in content
    plain = opencode._build_subprocess_env(tmp_path / "sandbox", "fake-key", base={})
    assert "OPENCODE_CONFIG_CONTENT" not in plain


@pytest.mark.parametrize("name", ["*.diff", "q?.diff", ".env", "app.env.local"])
def test_artifact_grant_cannot_expand_to_wildcards_or_env_files(
    tmp_path: Path,
    name: str,
) -> None:
    artifact = tmp_path / name
    artifact.write_text("not sent")
    with pytest.raises(ValueError, match="wildcard|protected"):
        opencode._build_subprocess_env(
            tmp_path / "sandbox",
            "fake-key",
            base={},
            cwd=str(tmp_path / "tree"),
            extra_read_files=(str(artifact),),
        )
