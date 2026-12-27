"""A kosa8 sandbox stand-in that runs commands on this machine.

Paths under /workspace map to a temporary directory, and a background command
runs as a real local process whose output the job reads by byte offset, the
way kosa8 Cloud serves it. It lets the tests drive DSPy's real worker.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Any


class FakeJob:
    def __init__(self, proc: subprocess.Popen, out: Path) -> None:
        self.proc, self.out, self.stopped = proc, out, False

    def read(self, offset: int = 0) -> dict[str, Any]:
        exited = self.proc.poll() is not None
        data = self.out.read_bytes()
        chunk = data[offset:]
        return {
            "output": chunk.decode("utf-8", "replace"),
            "next_offset": offset + len(chunk),
            "output_more": False,
            "state": "exited" if exited else "running",
        }

    def stop(self) -> dict[str, Any]:
        self.stopped = True
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=5)
        return {"state": "stopping"}


class FakeFiles:
    def __init__(self, sb: "FakeSandbox") -> None:
        self.sb = sb

    def write(self, path: str, content: bytes | str, *, append: bool = False, **_: Any) -> dict[str, Any]:
        if self.sb.files_501:
            err = RuntimeError("not_supported")
            err.status = 501
            raise err
        data = content.encode() if isinstance(content, str) else content
        with open(self.sb.host(path), "ab" if append else "wb") as f:
            f.write(data)
        self.sb.writes.append((path, append, len(data)))
        return {"path": path}


class FakeSandbox:
    def __init__(self, root: Path, sid: str = "sbx_fake") -> None:
        self.root, self.id = root, sid
        self.files = FakeFiles(self)
        self.jobs: list[FakeJob] = []
        self.writes: list[tuple[str, bool, int]] = []
        self.deleted = False
        self.files_501 = False

    def host(self, path: str) -> Path:
        assert path.startswith("/workspace"), path
        return self.root / path[len("/workspace/"):]

    def exec(self, cmd: list[str], **_: Any) -> Any:
        argv = [a.replace("/workspace", str(self.root)) for a in cmd]
        p = subprocess.run(argv, capture_output=True, text=True)
        return type("R", (), {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr})()

    def exec_background(self, cmd: list[str], *, timeout_s: int | None = None, **_: Any) -> FakeJob:
        argv = [a.replace("/workspace", str(self.root)) for a in cmd]
        out = self.root / f".job{len(self.jobs)}.out"
        with open(out, "wb") as f:
            proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        job = FakeJob(proc, out)
        self.jobs.append(job)
        return job

    def delete(self) -> None:
        self.deleted = True
        for job in self.jobs:
            job.stop()


class FakeSandboxes:
    def __init__(self, root: Path) -> None:
        self.root, self.created = root, []

    def create(self, **kwargs: Any) -> FakeSandbox:
        self.created.append(kwargs)
        root = self.root / f"sb{len(self.created)}"
        (root).mkdir(parents=True)
        return FakeSandbox(root)


class FakeCloud:
    def __init__(self, root: Path) -> None:
        self.sandboxes = FakeSandboxes(root)
