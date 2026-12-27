import sys
from pathlib import Path

import pytest
from dspy.primitives.code_interpreter import (
    CodeExecutionError,
    CodeInterpreter,
    CodeInterpreterError,
    FinalOutput,
)

from dspy_kosa8 import Kosa8Interpreter
from tests.fake_cloud import FakeCloud, FakeSandbox


@pytest.fixture
def python3_on_path(tmp_path, monkeypatch):
    """The worker command calls `python3`; make it this interpreter."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")


@pytest.fixture
def cloud(tmp_path, python3_on_path):
    return FakeCloud(tmp_path / "cloud")


def test_implements_the_dspy_protocol():
    assert isinstance(Kosa8Interpreter(), CodeInterpreter)


def test_state_persists_and_stdout_comes_back(cloud):
    with Kosa8Interpreter(cloud=cloud) as interp:
        assert interp.execute("x = 21") is None
        assert interp.execute("print(x * 2)").strip() == "42"


def test_variables_are_injected(cloud):
    with Kosa8Interpreter(cloud=cloud) as interp:
        assert interp.execute("print(name.upper())", {"name": "kosa8"}).strip() == "KOSA8"


def test_host_tools_run_on_the_host(cloud):
    seen = []

    def lookup(key):
        seen.append(key)
        return {"value": key * 2}

    with Kosa8Interpreter(tools={"lookup": lookup}, cloud=cloud) as interp:
        out = interp.execute("r = lookup('ab')\nprint(r['value'])")
    assert out.strip() == "abab"
    assert seen == ["ab"]


def test_submit_returns_final_output(cloud):
    with Kosa8Interpreter(output_fields=[{"name": "answer"}], cloud=cloud) as interp:
        result = interp.execute("SUBMIT(answer='done')")
    assert isinstance(result, FinalOutput)
    assert result.output == {"answer": "done"}


def test_errors_map_like_dspy(cloud):
    with Kosa8Interpreter(cloud=cloud) as interp:
        with pytest.raises(SyntaxError):
            interp.execute("def (")
        with pytest.raises(CodeExecutionError):
            interp.execute("1 / 0")
        # a recoverable error keeps the session
        assert interp.execute("print('still here')").strip() == "still here"


def test_creates_with_defaults_and_deletes_on_shutdown(cloud):
    interp = Kosa8Interpreter(cloud=cloud, labels={"run": "t1"}, egress={"internet": False})
    interp.start()
    sandbox = interp._sandbox
    assert cloud.sandboxes.created == [
        {"labels": {"integration": "dspy", "run": "t1"}, "template": "python", "ttl_s": 3600, "egress": {"internet": False}}
    ]
    interp.shutdown()
    assert sandbox.deleted
    with pytest.raises(CodeInterpreterError):
        interp.execute("1")


def test_never_deletes_a_sandbox_it_was_given(tmp_path, python3_on_path):
    root = tmp_path / "own"
    root.mkdir()
    sandbox = FakeSandbox(root)
    with Kosa8Interpreter(sandbox=sandbox) as interp:
        assert interp.sandbox_id == "sbx_fake"
        interp.execute("print(1)")
    assert not sandbox.deleted
    assert sandbox.jobs[0].stopped


def test_requests_are_appended_not_rewritten(cloud):
    with Kosa8Interpreter(cloud=cloud) as interp:
        interp.execute("print(1)")
        interp.execute("print(2)")
        writes = interp._sandbox.writes
    requests = [w for w in writes if w[0].endswith("in.jsonl") and w[2] > 0]
    assert len(requests) == 2 and all(append for _, append, _ in requests)


def test_a_worker_that_dies_ends_the_session(cloud):
    interp = Kosa8Interpreter(cloud=cloud)
    interp.start()
    interp._process.stop()
    with pytest.raises(CodeInterpreterError):
        interp.execute("print(1)")
    interp.shutdown()


def test_works_as_an_interpreter_factory(cloud):
    import dspy
    from functools import partial
    from dspy.primitives.code_interpreter import _create_interpreter

    factory = partial(Kosa8Interpreter, cloud=cloud)
    interp = _create_interpreter(factory)
    assert isinstance(interp, Kosa8Interpreter)
    with dspy.context(interpreter_factory=factory):
        assert isinstance(_create_interpreter(None), Kosa8Interpreter)


def test_falls_back_to_commands_when_the_files_api_is_missing(tmp_path, python3_on_path):
    root = tmp_path / "old-host"
    root.mkdir()
    sandbox = FakeSandbox(root)
    sandbox.files_501 = True
    with Kosa8Interpreter(sandbox=sandbox, tools={"twice": lambda n: n * 2}) as interp:
        assert interp.execute("print(twice(21))").strip() == "42"
    assert sandbox.writes == []
