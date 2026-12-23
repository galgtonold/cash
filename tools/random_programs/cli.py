"""The command line: draw, play, judge, shrink and report."""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
import tempfile
import threading
import time
import traceback
from pathlib import Path

from tools.random_programs import kernel
from tools.random_programs.grammar import HELPERS, draw
from tools.random_programs.judge import BrokenProgram, Difference, Judge
from tools.random_programs.program import Program, to_text
from tools.random_programs.scripts import FUNCTIONS, SHARED, ScriptJudge, draw_script
from tools.random_programs.shrink import shrink


def _repaired(program: Program, judge: Judge) -> Program:
    """*program* without the cells and edits that fail in plain Python."""
    for _ in range(12):
        try:
            for step, version in zip(program.steps, program.versions()):
                if step[0] in ("all", "run"):
                    judge.top(version)
            return program
        except BrokenProgram:
            failed = len(judge._tops[version]) - 1
            cell_id = version.cells[failed][0]
            changed = [s for s in program.steps if s[0] in ("edit", "insert") and cell_id in s[1:3]]
            if changed:
                steps = [s for s in program.steps if s is not changed[-1]]
            else:
                steps = [s for s in program.steps if s[0] not in ("run", "edit") or s[1] != cell_id]
                program.cells = [c for c in program.cells if c[0] != cell_id]
            known = {c for c, _ in program.cells} | {s[2] for s in steps if s[0] == "insert"}
            program.steps = [s for s in steps if s[0] not in ("run", "edit") or s[1] in known]
    raise BrokenProgram("still fails in plain Python after repairs")


def _worst(found: list[Difference]) -> Difference | None:
    ranked = sorted(found, key=lambda d: {"DIED": 0, "WRONG": 0, "WARNED": 1, "NEWER": 1, "AS-CLICKED": 2}[d.verdict])
    return ranked[0] if ranked else None


def _kind(found: Difference) -> tuple:
    """What a smaller program must keep: the verdict, and which error, if any."""
    error = found.cash.rsplit("\n", 1)[-1].partition(":")[0] if "Error: " in found.cash else ""
    return found.verdict, error


def _play_one(task: tuple[int, str, str, float, tuple[str, ...]]) -> dict:
    seed, config, root, shrink_seconds, without = task
    started = time.monotonic()
    scripts = config == "script"
    judge = ScriptJudge(root) if scripts else Judge(root, config)
    result: dict = {"seed": seed, "verdict": "OK", "config": config}
    try:
        program = draw_script(seed, without) if scripts else _repaired(draw(seed, without), judge)
        found = judge.check(program)
        worst = _worst(found)
        if worst is not None:
            result.update(verdict=worst.verdict)
            if shrink_seconds and worst.verdict in ("WRONG", "DIED"):

                def fails(candidate: Program) -> bool:
                    try:
                        again = _worst(judge.check(candidate))
                        if scripts and again and (again.cell != worst.cell or "<nothing>" in (again.cash, again.top)):
                            return False
                    except (BrokenProgram, SyntaxError, IndexError, ValueError):
                        return False
                    # Cutting a seed makes a new difference, not a smaller one.
                    unseeded = "RANDOM-UNSEEDED" in (again.warned if again else ())
                    return again is not None and _kind(again) == _kind(worst) and not unseeded

                # A second look before minutes go into it.
                if not fails(program):
                    result["verdict"] = "FLAKY"
                else:
                    program = shrink(program, fails, worst.step, shrink_seconds)
                    found = judge.check(program)
            result.update(program=program.as_json(), differences=[d.__dict__ for d in found[:6]])
    except BrokenProgram as exc:
        result.update(verdict="BROKEN", why=str(exc)[-300:])
    except Exception:  # the tool's own fault: reported, never counted as a pass
        result.update(verdict="TOOL-ERROR", why=traceback.format_exc()[-1500:])
    result["seconds"] = round(time.monotonic() - started, 2)
    return result


def report(result: dict) -> str:
    lines = [f"===== seed {result['seed']} {result['verdict']} ({result['config']}, {result['seconds']} s)"]
    if "program" in result:
        lines.append(to_text(Program.from_json(result["program"])))
        lines += ["--- differences", *(Difference(**d).line() for d in result["differences"])]
    if "why" in result:
        lines.append(result["why"])
    return "\n".join(lines)


def confirm(result: dict, root: str) -> str:
    """Judge the finding again in real Jupyter kernels, in the settings it was
    found with and in a user's own; a script, in new interpreters."""
    from tools.random_programs.jupyter import JupyterKernel

    if result["config"] == "script":
        worst = _worst(ScriptJudge(root, real=True).check(Program.from_json(result["program"])))
        return f"seed {result['seed']} in new interpreters: {worst.line() if worst else 'no difference'}"
    lines = []
    for config in dict.fromkeys([result["config"], "default"]):
        found = Judge(root, config, JupyterKernel).check(Program.from_json(result["program"]))
        worst = _worst(found)
        lines.append(f"seed {result['seed']} in Jupyter, {config}: {worst.line() if worst else 'no difference'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.random_programs", description=__doc__)
    parser.add_argument("--seeds", default="0:200", help="which programs: FIRST:STOP, or one number (default 0:200)")
    parser.add_argument("--seconds", type=float, default=0, help="stop starting programs after this long")
    parser.add_argument("--config", choices=sorted(kernel.CONFIGS), default="eager")
    parser.add_argument("--scripts", action="store_true", help="scripts around @cash.cache, not notebooks")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--shrink", type=float, default=60, help="seconds spent making each finding smaller")
    parser.add_argument(
        "--without",
        default="",
        help="comma-separated ingredients to leave out (names in grammar.HELPERS, scripts.FUNCTIONS and SHARED)",
    )
    parser.add_argument("--show", action="store_true", help="print each program, not only the findings")
    parser.add_argument("--json", type=Path, help="append one line per program here")
    parser.add_argument(
        "--confirm", action="store_true", help="run each finding again in real Jupyter kernels, or new interpreters"
    )
    args = parser.parse_args(argv)
    without = tuple(name for name in args.without.split(",") if name)
    unknown = set(without) - {name for name, _source, _calls in HELPERS} - {*FUNCTIONS, *SHARED}
    if unknown:
        parser.error(f"no such ingredient: {', '.join(sorted(unknown))}")
    first, _, stop = args.seeds.partition(":")
    seeds = range(int(first), int(stop) if stop else int(first) + 1)

    kernel.preload(with_cash=True)
    config, drawn = ("script", draw_script) if args.scripts else (args.config, draw)
    verdicts: collections.Counter = collections.Counter()
    failed: list[dict] = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="random-programs-") as root:
        tasks = ((seed, config, root, args.shrink, without) for seed in seeds)
        with multiprocessing.get_context("fork").Pool(args.jobs, maxtasksperchild=50) as pool:

            def wanted():  # the pool reads ahead, so a time limit is checked as tasks are handed out
                for task in tasks:
                    if args.seconds and time.monotonic() - started > args.seconds:
                        return
                    slots.acquire()
                    yield task

            slots = threading.Semaphore(args.jobs * 2)
            for result in pool.imap_unordered(_play_one, wanted()):
                slots.release()
                verdicts[result["verdict"]] += 1
                if args.json:
                    with args.json.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(result) + "\n")
                if result["verdict"] not in ("OK", "BROKEN", "WARNED", "NEWER", "AS-CLICKED"):
                    failed.append(result)
                    print(report(result), flush=True)
                elif args.show:
                    print(report(result) + "\n" + to_text(drawn(result["seed"], without)), flush=True)
        if args.confirm:
            for result in failed:
                if "program" in result:
                    print(confirm(result, root), flush=True)
    counts = ", ".join(f"{n} {verdict}" for verdict, n in sorted(verdicts.items()))
    print(f"{sum(verdicts.values())} programs in {time.monotonic() - started:.0f} s: {counts}")
    return 1 if failed else 0
