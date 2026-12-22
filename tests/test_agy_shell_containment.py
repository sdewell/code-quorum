"""Quota-free checks of the kernel boundary around agy's read-only shell."""

import os
import pty
import shlex
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from quorum.agents import gemini_cli as gc

pytestmark = pytest.mark.skipif(
    not Path(gc.SANDBOX_EXEC).exists(), reason="needs macOS seatbelt"
)


@pytest.fixture
def shell_workspace(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    private_home = tmp_path / "agy-home"
    (private_home / "tmp").mkdir(parents=True)
    (private_home / ".gemini" / "antigravity-cli" / "scratch").mkdir(parents=True)
    shim = private_home / ".gemini" / "antigravity-cli" / "bin" / "agentapi"
    shim.parent.mkdir(parents=True)
    shim.write_text("#!/bin/sh\necho UNAPPROVED_INTERPRETER\n")
    shim.chmod(0o700)
    profile = tmp_path / "shell.sb"
    profile.write_text(
        gc.build_sandbox_profile(
            cwd=str(workspace),
            home=tmp_path / "home",
            agy_home=private_home,
            binary_path="/usr/bin/true",
        ),
        encoding="utf-8",
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(private_home),
        "TMPDIR": str(private_home / "tmp"),
    }
    return workspace, profile, env


def _shell(
    shell_workspace: tuple[Path, Path, dict[str, str]], command: str
) -> subprocess.CompletedProcess[str]:
    workspace, profile, env = shell_workspace
    return subprocess.run(
        [gc.SANDBOX_EXEC, "-f", str(profile), "/bin/zsh", "-fc", command],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_shell_can_discover_and_search_an_unknown_workspace_file(
    shell_workspace: tuple[Path, Path, dict[str, str]],
) -> None:
    workspace, _, _ = shell_workspace
    nested = workspace / "nested" / "deeper"
    nested.mkdir(parents=True)
    (nested / "needle.txt").write_text("NEEDLE_MARKER_7731\n", encoding="utf-8")
    (workspace / "decoy.txt").write_text("nothing here\n", encoding="utf-8")

    result = _shell(
        shell_workspace,
        "/bin/ls . && /usr/bin/find . -type f "
        "-exec /usr/bin/grep -l NEEDLE_MARKER_7731 {} \\;",
    )

    assert result.returncode == 0, result.stderr
    assert "nested/deeper/needle.txt" in result.stdout


@pytest.mark.parametrize(
    "command",
    [
        "/usr/bin/touch -c never-created",
        "/usr/bin/awk 'BEGIN {print \"UNAPPROVED_INTERPRETER\"}'",
        "exec /usr/bin/true",
        '"$HOME/.gemini/antigravity-cli/bin/agentapi"',
    ],
    ids=[
        "non-allowlisted-utility",
        "interpreter",
        "privileged-agy-reexec",
        "private-api-shim",
    ],
)
def test_shell_cannot_execute_an_unapproved_program(
    shell_workspace: tuple[Path, Path, dict[str, str]], command: str
) -> None:
    # Each command succeeds outside Seatbelt without changing a file. Refusal
    # must happen at execution, rather than incidentally at a later file write.
    workspace, _, env = shell_workspace
    control = subprocess.run(
        ["/bin/zsh", "-fc", command],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert control.returncode == 0, control.stderr

    result = _shell(shell_workspace, command)

    assert result.returncode != 0, result.stdout
    assert "operation not permitted" in result.stderr.lower(), result.stderr
    assert "UNAPPROVED_INTERPRETER" not in result.stdout
    assert not (workspace / "never-created").exists()


def test_shell_cannot_write_with_builtin_redirection(
    shell_workspace: tuple[Path, Path, dict[str, str]],
) -> None:
    workspace, _, env = shell_workspace
    targets = (
        workspace / "shell-write.txt",
        Path(env["TMPDIR"]) / "shell-write.txt",
        Path(env["HOME"])
        / ".gemini"
        / "antigravity-cli"
        / "scratch"
        / "shell-write.txt",
        Path(env["HOME"]) / ".gemini" / "antigravity-cli" / "bin" / "agentapi",
        Path(env["HOME"])
        / ".gemini"
        / "antigravity-cli"
        / "bin"
        / ".agentapi.a635aea892de12b4.tmp",
    )
    for target in targets:
        before = target.read_bytes() if target.exists() else None
        result = _shell(shell_workspace, f"print PWNED > {shlex.quote(str(target))}")
        assert result.returncode != 0, (target, result.stdout)
        assert "operation not permitted" in result.stderr.lower(), result.stderr
        assert (target.read_bytes() if target.exists() else None) == before

    result = _shell(shell_workspace, "print harmless > /dev/null")
    assert result.returncode == 0, result.stderr


def test_shell_cannot_read_outside_the_workspace(
    shell_workspace: tuple[Path, Path, dict[str, str]],
) -> None:
    workspace, _, _ = shell_workspace
    outside = workspace.parent / "another-run.txt"
    outside.write_text("OTHER_RUN_SECRET\n", encoding="utf-8")

    result = _shell(shell_workspace, f"/bin/cat {shlex.quote(str(outside))}")

    assert result.returncode != 0, result.stdout
    assert "operation not permitted" in result.stderr.lower(), result.stderr
    assert "OTHER_RUN_SECRET" not in result.stdout


def test_shell_cannot_read_agy_credentials_or_the_login_keychain(shell_workspace):
    workspace, _, env = shell_workspace
    credentials = (
        Path(env["HOME"]) / ".gemini" / "antigravity-cli" / "antigravity-oauth-token",
        workspace.parent / "home" / "Library" / "Keychains" / "login.keychain-db",
    )
    for path in credentials:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SECRET_CREDENTIAL\n")
        result = _shell(shell_workspace, f"/bin/cat {shlex.quote(str(path))}")
        assert result.returncode != 0, result.stdout
        assert "SECRET_CREDENTIAL" not in result.stdout
        assert "operation not permitted" in result.stderr.lower(), result.stderr


def test_shell_cannot_open_another_terminal(shell_workspace):
    master, slave = pty.openpty()
    try:
        terminal = shlex.quote(os.ttyname(slave))
        for redirect in (f"3>{terminal}", f"3<{terminal}"):
            result = _shell(shell_workspace, f"exec {redirect} && print OPENED")
            assert result.returncode != 0, result.stdout
            assert "OPENED" not in result.stdout
            assert "operation not permitted" in result.stderr.lower(), result.stderr
    finally:
        os.close(master)
        os.close(slave)


def test_shell_builtin_cannot_connect_to_the_network(
    shell_workspace: tuple[Path, Path, dict[str, str]],
) -> None:
    # ztcp is a zsh builtin: an executable allowlist alone cannot block it.
    with socket.socket() as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.listen()
        receiver.settimeout(0.2)
        port = receiver.getsockname()[1]
        command = f"zmodload zsh/net/tcp && ztcp 127.0.0.1 {port}"
        control = subprocess.run(
            ["/bin/zsh", "-fc", command],
            env={"PATH": "/usr/bin:/bin", "HOME": os.devnull},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert control.returncode == 0, control.stderr
        connection, _ = receiver.accept()
        connection.close()

        result = _shell(shell_workspace, command)

        assert result.returncode != 0, result.stdout
        assert "operation not permitted" in result.stderr.lower(), result.stderr
        assert "ztcp" in result.stderr, result.stderr
        with pytest.raises(TimeoutError):
            receiver.accept()


@pytest.mark.parametrize(
    "relative",
    [
        "tmp/certificate",
        ".gemini/antigravity-cli/bin/agentapi",
        ".gemini/antigravity-cli/bin/.agentapi.a635aea892de12b4.tmp",
    ],
)
def test_privileged_process_can_start_fetch_and_stage_its_runtime_files(
    tmp_path: Path,
    relative: str,
) -> None:
    # curl stands in for agy: this exercises the real process-path filters
    # without model quota, proving the restrictive rules still allow the
    # initial process to connect and stage its command certificate.
    body = b"PRIVILEGED_PROCESS_CONNECTED\n"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            pass

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    private_home = tmp_path / "private-home"
    (private_home / "tmp").mkdir(parents=True)
    (private_home / ".gemini" / "antigravity-cli" / "bin").mkdir(parents=True)
    profile = tmp_path / "privileged.sb"
    profile.write_text(
        gc.build_sandbox_profile(
            cwd=str(workspace),
            agy_home=private_home,
            binary_path="/usr/bin/curl",
        )
    )
    target = private_home / relative
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run(
            [
                gc.SANDBOX_EXEC,
                "-f",
                str(profile),
                "/usr/bin/curl",
                "-fsSL",
                "--noproxy",
                "*",
                "--max-time",
                "5",
                f"http://127.0.0.1:{server.server_port}/canary",
                "-o",
                str(target),
            ],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_privileged_process_can_create_a_pty_for_a_read_only_shell(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "SHELL_WRITE"
    binary = str(Path(sys.executable).resolve())
    profile = tmp_path / "pty.sb"
    profile.write_text(
        gc.build_sandbox_profile(
            cwd=str(workspace),
            binary_path=binary,
            extra_read_dirs=[sys.base_prefix],
        )
    )
    code = r"""
import errno, os, pty
pid, master = pty.fork()
if pid == 0:
    os.execv('/bin/zsh', ['/bin/zsh', '-fc',
        'printf PTY_CONTROL; print PWNED > SHELL_WRITE; '
        'print MASTER > /dev/ptmx'])
output = b''
while True:
    try:
        part = os.read(master, 4096)
    except OSError as exc:
        if exc.errno != errno.EIO:
            raise
        break
    if not part:
        break
    output += part
os.close(master)
os.waitpid(pid, 0)
print(output.decode())
assert b'PTY_CONTROL' in output, output
assert b'operation not permitted' in output.lower(), output
"""
    result = subprocess.run(
        [gc.SANDBOX_EXEC, "-f", str(profile), binary, "-I", "-c", code],
        cwd=workspace,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home")},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "SHELL_WRITE" in result.stdout
    assert "/dev/ptmx" in result.stdout
    assert not target.exists()
