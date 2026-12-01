"""A purity report whose file the disk refuses (full, or read-only) is
counted as unwritten, and the next process walks the function again and
serves the same value under the same key.

A test that reads reports back in a later process failed once on a nearly
full disk, with nothing in its counts to say that a write had been refused:
the reports were worked out, not stored, and the next process missed them.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from tests._scripts import run_python

_RUNNER = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import cash, app
    from cash.analysis import report_store, scan_store
    if sys.argv[2] == "refuse":
        scan_store.write_json = lambda directory, file, data: False
    top = cash.cache(app.top)
    value = top(3)
    key = top.explain(3).cache_key
    report_store.flush()
    print(json.dumps({"stats": report_store.status(), "key": key, "value": value}))
    """
)

_APP = """
def helper(x):
    total = 0
    for i in range(x):
        total += i * i
    return total


def top(n):
    return helper(n) + 1
"""


def _run(code: Path, mode: str) -> dict:
    out = run_python("-c", _RUNNER, str(code), mode, cwd=code, cache_dir=code / ".cash")
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_refused_report_write_is_counted_and_the_next_process_walks_again(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    (code / "app.py").write_text(_APP, encoding="utf-8")
    refused = _run(code, "refuse")
    assert refused["value"] == 6
    assert refused["stats"]["unwritten"] >= 1 and refused["stats"]["stored"] == 0, refused["stats"]
    walked = _run(code, "write")
    assert walked["stats"]["loaded"] == 0 and walked["stats"]["missed"] >= 1, walked["stats"]
    assert walked["stats"]["stored"] >= 1 and not walked["stats"]["unwritten"], walked["stats"]
    assert (walked["key"], walked["value"]) == (refused["key"], refused["value"])
    read = _run(code, "write")
    assert read["stats"]["loaded"] >= 1 and not read["stats"]["missed"], read["stats"]
    assert (read["key"], read["value"]) == (refused["key"], refused["value"])
