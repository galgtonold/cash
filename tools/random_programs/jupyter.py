"""A `Kernel` that is a real Jupyter kernel: what a finding is run again in."""

from __future__ import annotations

import ast
import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any

from tools.random_programs.kernel import CONFIGS, KernelDied, eager_setup, shown

__all__ = ["JupyterKernel"]

_REPO = Path(__file__).resolve().parents[2]
_FINGERPRINT = (_REPO / "tools" / "plain_checker" / "_fingerprint.py").read_text(encoding="utf-8")
#: The variables, as `kernel._names` reads them, in one expression.
_NAMES = (
    "(lambda d: (exec({source!r}, d), {{n: d['fingerprint'](v) for n, v in list(globals().items())"
    " if not n.startswith('_') and n not in ('In', 'Out', 'exit', 'quit', 'get_ipython', 'open') and"
    " type(v).__name__ not in ('function', 'module', 'type', 'builtin_function_or_method', 'ABCMeta')"
    " and not hasattr(v, 'cache_info')}})[1])({{}})"
).format(source=_FINGERPRINT)


class JupyterKernel:
    """Runs cells as `kernel.Kernel` does, seconds slower to start."""

    def __init__(self, work: str, notebook: str, config: str | None) -> None:
        from jupyter_client.manager import KernelManager

        env = {name: value for name, value in os.environ.items() if not name.startswith("CASH_")}
        env.update(CONFIGS[config] if config else {})
        env["CASH_CACHE_DIR"] = os.path.join(work, ".cash")
        env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_REPO)])
        self._manager: Any = KernelManager(kernel_name="python3")
        self._manager.kernel_spec.argv[0] = sys.executable
        self._manager.start_kernel(cwd=work, env=env)
        self._client = self._manager.client()
        self._client.start_channels()
        self._client.wait_for_ready(timeout=60)
        self._quietly(f"__vsc_ipynb_file__ = {notebook!r}")
        if config is not None:
            for source in ["%load_ext cash\n%cash_on", *(eager_setup() if config == "eager" else [])]:
                self._quietly(source)

    def _quietly(self, source: str) -> None:
        reply = self._client.execute_interactive(
            source, store_history=False, timeout=60, output_hook=lambda _message: None
        )
        if reply["content"]["status"] != "ok":
            raise KernelDied(f"setup failed: {reply['content']}")

    def run(self, cell_id: str, source: str) -> dict:
        out, err = [], []

        def hook(message: dict) -> None:
            kind, content = message["msg_type"], message["content"]
            if kind == "stream":
                (out if content["name"] == "stdout" else err).append(content["text"])
            elif kind == "execute_result":
                out.append(content["data"].get("text/plain", "") + "\n")

        with _sent_with(self._client.session, cell_id):
            try:
                reply = self._client.execute_interactive(source, timeout=60, output_hook=hook)
            except (TimeoutError, RuntimeError) as exc:
                raise KernelDied(repr(exc)) from exc
        content = reply["content"]
        error = content["ename"] if content["status"] == "error" else None
        warned = "".join(err)
        return {
            "out": shown("".join(out), error, content.get("evalue")),
            "error": error,
            "warned": sorted(set(re.findall(r"\b[A-Z]{3,}(?:-[A-Z]+)+\b", warned))),
            "stderr": warned[-4000:],
            "names": self._names(),
        }

    def _names(self) -> dict[str, str]:
        """Read through the request's ``user_expressions``, which cash, like
        IPython's history, never sees as a cell."""
        reply = self._client.execute("", silent=True, user_expressions={"names": _NAMES}, reply=True, timeout=60)
        answer = reply["content"]["user_expressions"]["names"]
        if answer["status"] != "ok":
            raise KernelDied(f"could not read the variables: {answer}")
        return ast.literal_eval(answer["data"]["text/plain"])

    def close(self) -> None:
        self._client.stop_channels()
        self._manager.shutdown_kernel(now=False)


@contextlib.contextmanager
def _sent_with(session: Any, cell_id: str) -> Any:
    """Send the cell's id with it, as Jupyter does."""
    send = session.msg

    def msg(msg_type: str, *args: Any, **kwargs: Any) -> Any:
        message = send(msg_type, *args, **kwargs)
        if msg_type == "execute_request":
            message["metadata"]["cellId"] = cell_id
        return message

    session.msg = msg
    try:
        yield
    finally:
        del session.msg
