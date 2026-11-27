from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def find_free_port() -> int:
    """Allocate an ephemeral localhost TCP port without SO_REUSEADDR on Windows."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class ServerHandle:
    """Handle to a running `run.py` subprocess and its `httpx.Client`."""

    base_url: str
    port: int
    client: httpx.Client
    proc: subprocess.Popen[bytes]
    log_path: Path

    def read_logs(self) -> str:
        if self.log_path.exists():
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        return ""


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            proc.kill()
        proc.wait(timeout=5)


@pytest.fixture
def server_factory(tmp_path: Path) -> Callable[..., ServerHandle]:
    """Launch an isolated `python run.py` subprocess and yield a ServerHandle."""
    active_resources: list[tuple[httpx.Client, subprocess.Popen[bytes], Any]] = []
    launch_counter = 0

    def _start_server(
        chat_path: Path | str | None = None,
        *,
        omit_chat_flag: bool = False,
        extra_env: Mapping[str, str | None] | None = None,
        startup_timeout: float = 20.0,
    ) -> ServerHandle:
        nonlocal launch_counter
        launch_counter += 1

        port = find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        log_path = tmp_path / f"server_{launch_counter}.log"
        log_file = open(log_path, "w", encoding="utf-8", errors="replace")

        cmd = [sys.executable, "run.py"]
        if not omit_chat_flag:
            resolved_chat = Path(chat_path) if chat_path is not None else (REPO_ROOT / "data" / "team_chat.txt")
            cmd.extend(["--chat", str(resolved_chat)])
        cmd.extend(["--host", "127.0.0.1", "--port", str(port), "--no-browser"])

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["LLM_PROVIDER"] = "offline"
        env["LLM_API_KEY"] = ""
        env["OPENAI_API_KEY"] = ""
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value

        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        client = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(15.0, connect=2.0),
            trust_env=False,
        )
        active_resources.append((client, proc, log_file))

        deadline = time.monotonic() + startup_timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                logs = log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(
                    f"run.py exited early with code {proc.returncode}:\n{logs}"
                )
            try:
                resp = client.get("/api/health")
                if resp.status_code == 200 and resp.json().get("status") == "ok":
                    break
            except httpx.TransportError as exc:
                last_error = exc
            time.sleep(0.15)
        else:
            log_file.flush()
            logs = log_path.read_text(encoding="utf-8", errors="replace")
            raise TimeoutError(
                f"Timed out waiting for {base_url}/api/health (last_error={last_error!r}):\n{logs}"
            )

        return ServerHandle(
            base_url=base_url,
            port=port,
            client=client,
            proc=proc,
            log_path=log_path,
        )

    try:
        yield _start_server
    finally:
        for client, proc, log_file in reversed(active_resources):
            try:
                client.close()
            finally:
                try:
                    _terminate_process_tree(proc)
                finally:
                    log_file.close()
