# dspy-kosa8

Run the code that DSPy writes in a [kosa8](https://kosa8.com) Cloud sandbox: a microVM with its own kernel, not a process on your machine.

`Kosa8Interpreter` is a DSPy `CodeInterpreter`, so it works anywhere DSPy runs generated code: `dspy.RLM`, `dspy.ProgramOfThought` and `dspy.CodeAct`.

```bash
pip install dspy-kosa8
export KOSA8_API_KEY=k8c_live_...   # https://app.kosa8.com/app#keys
```

```python
import dspy
from dspy_kosa8 import Kosa8Interpreter

dspy.configure(lm=dspy.LM("openai/gpt-5-mini"))

rlm = dspy.RLM("context, query -> answer", interpreter_factory=Kosa8Interpreter)
print(rlm(context=open("report.txt").read(), query="What changed in Q3?").answer)
```

Or use it for every module at once:

```python
dspy.configure(interpreter_factory=Kosa8Interpreter)
```

## What you get

- **Isolation.** Generated code never sees your files, environment variables or credentials. Each interpreter gets its own sandbox.
- **State between steps.** Variables, imports and functions persist across `execute()` calls, as DSPy expects.
- **Host tools.** `dspy.RLM`'s LM calls and any tools you pass run on your machine; the sandbox only sees their JSON results.
- **Network control.** By default a kosa8 sandbox reaches only package registries, GitHub, Hugging Face and the main AI APIs. Pass `egress={"internet": False}` for none at all.
- **An audit trail.** Every sandbox and command is in your kosa8 audit log, labelled `integration=dspy`.
- **Same protocol as DSPy's own `LocalInterpreter`.** It reuses DSPy's worker script from your installed `dspy`, so host and sandbox always speak the same version.

## Options

```python
from functools import partial

factory = partial(
    Kosa8Interpreter,
    template="python",              # any template with python3
    ttl_s=3600,                     # deleted after this even if shutdown() never runs
    egress={"internet": False},
    labels={"project": "q3-report"},
    execution_timeout=120,          # seconds per execute(), tool calls included
)
rlm = dspy.RLM("context, query -> answer", interpreter_factory=factory)
```

Pass `sandbox=` to run in a sandbox you already have (it is never deleted for you), or `cloud=` to reuse a `kosa8.Cloud` client.

## How it works

The interpreter starts DSPy's `local_interpreter_worker.py` as a background command in the sandbox. Requests are appended to a file the worker reads; its answers come back on the command's output, which the host polls by byte offset, so a dropped connection loses nothing. Host tool calls and `SUBMIT` go through the same messages as DSPy's `LocalInterpreter`.

A kosa8 Cloud account on a paid plan is needed (from $1 a month). If your plan doesn't cover a call, the error says how to upgrade, including `kosa8 upgrade` from the CLI.

## License

MIT
