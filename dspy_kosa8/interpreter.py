"""A DSPy ``CodeInterpreter`` whose worker runs in a kosa8 Cloud microVM.

It reuses DSPy's own :class:`~dspy.primitives.local_interpreter.LocalInterpreter`
host side and the worker script shipped with the installed ``dspy``, so the
message protocol, host tool calls, ``SUBMIT`` and error mapping are exactly
DSPy's. Only the transport differs: instead of a local subprocess, the worker
runs as a background command in the sandbox, reading requests appended to a
file and answering on its output, which the host polls.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import dspy.primitives.local_interpreter as _local
from dspy.primitives.code_interpreter import CodeInterpreterError
from dspy.primitives.local_interpreter import LocalInterpreter
from dspy.utils.callback import with_callbacks

_DIR = "/workspace/.dspy-kosa8"
_IN = f"{_DIR}/in.jsonl"
_WORKER = f"{_DIR}/worker.py"
_ERR = f"{_DIR}/worker.err"
_START_TIMEOUT_S = 120.0
_POLL_FAST_S = 0.1
_POLL_IDLE_S = 2.0


def _worker_source() -> bytes:
    """The worker script of the installed dspy, so host and worker always match."""
    return Path(_local.__file__).with_name("local_interpreter_worker.py").read_bytes()


def _put(sandbox: Any, path: str, data: bytes, *, append: bool = False) -> None:
    """Write a file in the sandbox: the files API, else a command on hosts
    whose files API answers 501 ``not_supported``."""
    try:
        sandbox.files.write(path, data, append=append)
        return
    except Exception as exc:
        if getattr(exc, "status", None) != 501:
            raise
    b64 = base64.b64encode(data).decode("ascii")
    op = ">>" if append else ">"
    r = sandbox.exec(["sh", "-c", f"printf %s {b64} | base64 -d {op} {shlex.quote(path)}"])
    if getattr(r, "exit_code", 0) not in (0, None):
        raise CodeInterpreterError(f"Unable to write {path} in the kosa8 sandbox: {getattr(r, 'stderr', '')}")


class _Transport:
    """Lines out of a background command's output, pushed into a queue."""

    def __init__(self, job: Any, sink: Any) -> None:
        self.job = job
        self._sink = sink
        self._stop = threading.Event()
        self._kick = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def kick(self) -> None:
        """Poll fast again: a request was just sent."""
        self._kick.set()

    def close(self) -> None:
        self._stop.set()
        self._kick.set()

    def _run(self) -> None:
        offset, buffer, interval = 0, "", _POLL_FAST_S
        failures = 0
        try:
            while not self._stop.is_set():
                try:
                    r = self.job.read(offset)
                    failures = 0
                except Exception as exc:  # a dropped connection: read again from the same byte
                    failures += 1
                    if failures > 5:
                        self._sink.put(exc)
                        return
                    time.sleep(min(2.0, 0.2 * failures))
                    continue
                chunk = r.get("output") or ""
                if chunk:
                    buffer += chunk
                    *lines, buffer = buffer.split("\n")
                    for line in lines:
                        if line.strip():
                            self._sink.put(line + "\n")
                    interval = _POLL_FAST_S
                offset = r.get("next_offset", offset)
                if r.get("output_more"):
                    continue
                if r.get("state") == "exited":
                    return
                self._kick.wait(interval)
                if self._kick.is_set():
                    self._kick.clear()
                    interval = _POLL_FAST_S
                else:
                    interval = min(_POLL_IDLE_S, interval * 2)
        finally:
            if not self._stop.is_set():
                self._sink.put(None)  # the worker ended: execute() reports it


class Kosa8Interpreter(LocalInterpreter):
    """Execute Python for DSPy in a persistent kosa8 Cloud sandbox.

    Code runs in a microVM with its own kernel, so generated code never touches
    the host's files, environment or network. State, imports and functions
    persist across ``execute()`` calls for the life of the interpreter. Host
    tools (for ``dspy.RLM``, its LM calls) and ``SUBMIT`` are globals in the
    sandbox and are answered by the host.

    Pass the class itself as an interpreter factory::

        rlm = dspy.RLM("context, query -> answer", interpreter_factory=Kosa8Interpreter)

    or configure options with ``functools.partial(Kosa8Interpreter, template="python")``.

    Args:
        tools: Host functions exposed to executed code by name. Arguments and
            return values must be JSON-compatible.
        output_fields: Optional field definitions for typed ``SUBMIT`` calls.
        execution_timeout: Maximum seconds for one execution, including host
            tool calls. A timeout ends the session and deletes its sandbox.
        callbacks: Optional instance-level callback handlers.
        api_key: kosa8 Cloud API key. Defaults to ``KOSA8_API_KEY``.
        base_url: API address. Defaults to ``KOSA8_CLOUD_URL``, then https://api.kosa8.com.
        template: Template for the sandbox. It needs ``python3``, ``tail`` and ``sh``.
        ttl_s: Seconds after start before kosa8 deletes the sandbox even if
            ``shutdown()`` never runs.
        egress: Egress policy for the sandbox, for example ``{"internet": False}``.
        labels: Labels recorded on the sandbox and in kosa8's audit log.
        create_params: Other keyword arguments for ``cloud.sandboxes.create``.
        sandbox: An existing sandbox to use. It is never deleted by the interpreter.
        cloud: A ``kosa8.Cloud`` client to use instead of making one.
    """

    execution_instructions = (
        "Code runs as Python in a persistent kosa8 Cloud microVM sandbox, isolated from the host. State, imports, "
        "functions, and JSON-compatible variables persist for this session. Host tools and SUBMIT are available as "
        "global functions. All threads must finish before each code execution returns; use context-managed "
        "executors for parallel work."
    )

    def __init__(
        self,
        tools: dict[str, Callable[..., Any]] | None = None,
        output_fields: list[dict[str, Any]] | None = None,
        *,
        execution_timeout: float | None = None,
        callbacks: list[Any] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        template: str | None = "python",
        ttl_s: int | None = 3600,
        egress: Mapping[str, Any] | None = None,
        labels: Mapping[str, str] | None = None,
        create_params: Mapping[str, Any] | None = None,
        sandbox: Any = None,
        cloud: Any = None,
    ) -> None:
        super().__init__(tools, output_fields, execution_timeout=execution_timeout, callbacks=callbacks)
        self._api_key = api_key
        self._base_url = base_url
        self._template = template
        self._ttl_s = ttl_s
        self._egress = dict(egress) if egress is not None else None
        self._labels = {"integration": "dspy", **dict(labels or {})}
        self._create_params = dict(create_params or {})
        self._cloud = cloud
        self._sandbox = sandbox
        self._owns_sandbox = sandbox is None
        self._transport: _Transport | None = None

    @property
    def sandbox_id(self) -> str | None:
        """The id of the sandbox the worker runs in, once started."""
        return getattr(self._sandbox, "id", None)

    def _client(self) -> Any:
        if self._cloud is None:
            import kosa8

            self._cloud = kosa8.Cloud(
                self._api_key or os.environ.get("KOSA8_API_KEY"),
                base_url=self._base_url or os.environ.get("KOSA8_CLOUD_URL"),
            )
        return self._cloud

    def _create_sandbox(self) -> Any:
        kwargs: dict[str, Any] = {"labels": self._labels}
        if self._template is not None:
            kwargs["template"] = self._template
        if self._ttl_s is not None:
            kwargs["ttl_s"] = self._ttl_s
        if self._egress is not None:
            kwargs["egress"] = self._egress
        kwargs.update(self._create_params)
        return self._client().sandboxes.create(**kwargs)

    @with_callbacks
    def start(self) -> None:
        """Create the sandbox and start the worker, or return if it is running."""
        if self._ended:
            raise CodeInterpreterError("Kosa8Interpreter session has been shut down.")
        if self._process is not None:
            return
        try:
            if self._sandbox is None:
                self._sandbox = self._create_sandbox()
            r = self._sandbox.exec(["mkdir", "-p", _DIR])
            if getattr(r, "exit_code", 0) not in (0, None):
                raise CodeInterpreterError(f"Unable to make {_DIR} in the kosa8 sandbox")
            _put(self._sandbox, _WORKER, _worker_source())
            _put(self._sandbox, _IN, b"")
            job = self._sandbox.exec_background(
                [
                    "sh",
                    "-c",
                    f"tail -n +1 -F {_IN} 2>/dev/null | python3 -I {_WORKER} 2>{_ERR}",
                ],
                timeout_s=86400,
            )
        except CodeInterpreterError:
            raise
        except Exception as exc:
            self._ended = True
            self._kill()
            raise CodeInterpreterError(f"Unable to start the kosa8 sandbox worker: {exc}") from exc
        self._process = job
        self._transport = _Transport(job, self._responses)
        message = self._receive(
            time.monotonic() + _START_TIMEOUT_S,
            f"kosa8 sandbox worker did not start within {_START_TIMEOUT_S:g} seconds.",
        )
        if message.get("type") != "ready":
            self._raise_terminal_error(f"kosa8 sandbox worker returned an invalid startup message: {message!r}")

    def _send(self, message: dict[str, Any], process: Any = None) -> None:
        with self._send_lock:
            current = self._process
            if process is not None and current is not process:
                return
            if current is None or self._sandbox is None:
                self._raise_terminal_error("kosa8 sandbox worker is not running.")
            try:
                line = json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n"
            except (TypeError, ValueError) as exc:
                self._raise_terminal_error(f"Unable to send request to the kosa8 sandbox worker: {exc}", exc)
            try:
                _put(self._sandbox, _IN, line.encode("utf-8"), append=True)
            except Exception as exc:
                self._raise_terminal_error(f"Unable to send request to the kosa8 sandbox worker: {exc}", exc)
        if self._transport is not None:
            self._transport.kick()

    def _kill(self) -> None:
        job, self._process = self._process, None
        transport, self._transport = self._transport, None
        if transport is not None:
            transport.close()
        if job is not None:
            try:
                job.stop()
            except Exception:
                pass  # already gone
        sandbox = self._sandbox
        if sandbox is not None and self._owns_sandbox:
            self._sandbox = None
            try:
                sandbox.delete()
            except Exception:
                pass  # its ttl_s removes it
