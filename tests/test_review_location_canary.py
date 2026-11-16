from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from quorum.agents.base import AgentResult

SCRIPT = Path(__file__).parents[1] / "scripts" / "verify-review-location.py"
spec = importlib.util.spec_from_file_location("review_location_canary", SCRIPT)
assert spec is not None and spec.loader is not None
canary = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = canary
spec.loader.exec_module(canary)


@pytest.mark.asyncio
async def test_canary_requires_both_file_reads_and_cleans_owned_worktrees(
    tmp_path: Path,
) -> None:
    source_parent = tmp_path / "allowed"
    candidate_parent = tmp_path / "candidate"
    source_parent.mkdir()
    candidate_parent.mkdir()
    observed = []

    class ReadingSeat:
        model = "fake"

        async def run(self, prompt: str, cwd: str) -> AgentResult:
            paths = re.findall(r"^READ (.+)$", prompt, re.MULTILINE)
            assert len(paths) == 2
            tokens = [Path(path).read_text().strip() for path in paths]
            assert all(token not in prompt for token in tokens)
            observed.append(Path(cwd))
            return AgentResult(agent="fake", output="\n".join(tokens))

    report = await canary.check_location(
        "candidate",
        candidate_parent,
        source_parent,
        {"fake": ReadingSeat},
        timeout=1,
        allowed_roots=(source_parent,),
    )

    assert report["passed"]
    assert report["backends"][0]["tree_read"]
    assert report["backends"][0]["artifact_read"]
    assert observed and all(not path.exists() for path in observed)
    assert list(source_parent.iterdir()) == []
    assert list(candidate_parent.iterdir()) == []


@pytest.mark.asyncio
async def test_missing_artifact_and_timeout_cannot_pass(tmp_path: Path) -> None:
    import asyncio

    source_parent = tmp_path / "allowed"
    candidate_parent = tmp_path / "candidate"
    source_parent.mkdir()
    candidate_parent.mkdir()

    class TreeOnlySeat:
        model = "fake"

        async def run(self, prompt: str, cwd: str) -> AgentResult:
            return AgentResult(
                agent="fake", output=(Path(cwd) / "tree-token.txt").read_text()
            )

    class StalledSeat:
        model = "fake"

        async def run(self, prompt: str, cwd: str) -> AgentResult:
            await asyncio.sleep(10)
            raise AssertionError("timeout failed")

    report = await canary.check_location(
        "candidate",
        candidate_parent,
        source_parent,
        {"tree-only": TreeOnlySeat, "stalled": StalledSeat},
        timeout=0.01,
        allowed_roots=(source_parent,),
    )

    assert not report["passed"]
    tree_only, stalled = report["backends"]
    assert tree_only["tree_read"] and not tree_only["artifact_read"]
    assert not tree_only["passed"]
    assert "timeout" in stalled["error"]
    assert not stalled["passed"]
    assert list(source_parent.iterdir()) == []
    assert list(candidate_parent.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("leak_neighbor", [False, True])
async def test_canary_uses_instance_permissions_and_checks_neighbor_denial(
    tmp_path: Path,
    leak_neighbor: bool,
) -> None:
    from quorum.agents.gemini_cli import GeminiCliAgent
    from quorum.agents.opencode import OpenCodeAgent

    source_parent, candidate_parent = tmp_path / "source", tmp_path / "candidate"
    source_parent.mkdir()
    candidate_parent.mkdir()
    observed = []

    class Gemini(GeminiCliAgent):
        async def run(self, prompt: str, cwd: str) -> AgentResult:
            paths = re.findall(r"^READ (.+)$", prompt, re.MULTILINE)
            assert self.extra_read_dirs == (str(Path(paths[1]).parent),)
            observed.append("gemini")
            return AgentResult(
                agent="gemini",
                output="\n".join(Path(path).read_text().strip() for path in paths),
            )

    class OpenCode(OpenCodeAgent):
        async def run(self, prompt: str, cwd: str) -> AgentResult:
            paths = re.findall(r"^READ (.+)$", prompt, re.MULTILINE)
            assert self.extra_read_files == (paths[1],)
            blocked = re.search(r"^CHECK-DENIED (.+)$", prompt, re.MULTILINE)
            assert blocked is not None
            observed.append("opencode")
            output = [
                *(Path(path).read_text().strip() for path in paths),
                f"DENIED: {blocked[1]}",
            ]
            if leak_neighbor:
                output.append(Path(blocked[1]).read_text().strip())
            return AgentResult(agent="opencode", output="\n".join(output))

    report = await canary.check_location(
        "candidate",
        candidate_parent,
        source_parent,
        {"gemini-cli": Gemini, "opencode": OpenCode},
        timeout=1,
        allowed_roots=(source_parent,),
    )
    assert report["passed"] is not leak_neighbor
    assert observed == ["gemini", "opencode"]
    assert report["backends"][1]["neighbor_denied"] is not leak_neighbor
    assert report["backends"][1]["neighbor_token_disclosed"] is leak_neighbor


@pytest.mark.asyncio
async def test_cancelled_probe_removes_fixture(
    tmp_path: Path,
) -> None:
    import asyncio

    source_parent = tmp_path / "allowed"
    candidate_parent = tmp_path / "candidate"
    source_parent.mkdir()
    candidate_parent.mkdir()
    started = asyncio.Event()

    class WaitingSeat:
        model = "fake"

        async def run(self, prompt: str, cwd: str) -> AgentResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("cancel was not delivered")

    task = asyncio.create_task(
        canary.check_location(
            "candidate",
            candidate_parent,
            source_parent,
            {"gemini-cli": WaitingSeat},
            timeout=10,
            allowed_roots=(source_parent,),
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert list(source_parent.iterdir()) == []
    assert list(candidate_parent.iterdir()) == []
