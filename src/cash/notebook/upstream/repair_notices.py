"""Warnings about what a repair, or the values it builds on, leave behind
that a run from the top would not.

`warn_repair_changed_modules`: a statement above the cell re-ran to bring
it up to date and changed one of the user's modules
(NOTEBOOK-REPAIR-MODULE). `settings_changed_above` and
`warn_setting_changed_above`: a statement the cell builds on read a setting
(an environment variable, a module's data) that a statement above it
changed after it ran (NOTEBOOK-SETTING-ABOVE).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from ...control_markers import strip_markers
from ...diagnostics import log_diagnostic, warn_diagnostic
from ...exceptions import CashWarning
from ..cache_status import CacheStatus
from ..callee_reach import module_state_writes
from ..recorded_reads import ReadParts, ReadRecord

__all__ = [
    "SettingChanged",
    "ran_statements",
    "settings_changed_above",
    "warn_repair_changed_modules",
    "warn_setting_changed_above",
]

logger = logging.getLogger(__name__)

#: What a statement's metric says when its code did not run.
_NOT_RUN = frozenset((CacheStatus.RESTORED, CacheStatus.SKIPPED))


def _first_line(code: str) -> str:
    line = code.strip().splitlines()[0] if code.strip() else code
    return line if len(line) <= 60 else line[:57] + "..."


def ran_statements(executed_metrics: Iterable[Mapping[str, Any]]) -> list[str]:
    """The statements of a repair whose code ran, not served: one whose
    metric, or one of whose loop passes' metrics, was computed. In the
    order they ran."""
    ran: dict[str, None] = {}
    for metric in executed_metrics:
        code = metric.get("upstream_statement")
        if not code or code in ran:
            continue
        if CacheStatus.parse(metric.get("status")) not in _NOT_RUN:
            ran[code] = None
    return list(ran)


def warn_repair_changed_modules(
    ran: Iterable[str],
    user_ns: Mapping[str, Any],
    cells: Mapping[str, int],
    current_cell_idx: int,
) -> list[tuple[str, frozenset[str]]]:
    """NOTEBOOK-REPAIR-MODULE for each statement in *ran* (re-run
    above cell *current_cell_idx* to bring it up to date) that changes a
    local module (`module_state_writes`): ``a = lib.note(8)``, ``lib.FACTOR
    = 7``. The module keeps the change, which a plain kernel running the
    cell alone never makes, and a later Run All runs the statement again on
    a module that already holds it. What was warned about, as
    ``(statement, modules)``."""
    warned = []
    for code in ran:
        try:
            modules = module_state_writes(code, user_ns)
        except Exception:  # noqa: BLE001 - a user module's analysis may raise; no warning, as before
            continue
        if not modules:
            continue
        warned.append((code, modules))
        cell = cells.get(strip_markers(code).strip())
        where = f" in cell {cell + 1}" if cell is not None else ""
        names = ", ".join(repr(m) for m in sorted(modules))
        plural = "modules" if len(modules) > 1 else "module"
        what = (
            f"to bring cell {current_cell_idx + 1} up to date, cash ran {_first_line(code)!r}{where}, which "
            f"changes the {plural} {names}, and a later Run All runs it again on top of that change. "
            f"A plain kernel running this cell alone runs nothing above it, so cells a Run All runs after this "
            f"see the {plural} as a second Run All leaves {'them' if len(modules) > 1 else 'it'}, not as the first"
        )
        fix = (
            "for what a run from the top gives, restart the kernel and run the notebook from the top; "
            "run the cells in order rather than a cell below alone."
        )
        log_diagnostic(logger, "NOTEBOOK-REPAIR-MODULE", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-REPAIR-MODULE", what, fix, location=("<cash>", current_cell_idx + 1))
    return warned


class SettingChanged(NamedTuple):
    """A statement the cell builds on (*reader*, at *reader_cell*) read
    *setting*, which *writer* (at *writer_cell*, above it) changed after it ran."""

    reader: str
    reader_cell: int
    setting: str
    writer: str
    writer_cell: int


def _needed_by(trace: list, required_inputs: Iterable[str]) -> set[int]:
    """The indices of the statements of *trace* the cell's inputs are built
    from, following each one's inputs up the trace."""
    needed = set(required_inputs)
    found: set[int] = set()
    for i in range(len(trace) - 1, -1, -1):
        entry = trace[i]
        if entry.outputs and needed & set(entry.outputs):
            found.add(i)
            needed |= set(entry.inputs or ())
    return found


def _changed_reads(recorded: ReadParts, record: ReadRecord) -> Iterable[tuple[str, str]]:
    """``(label, the statement that left it)`` for each environment read or
    piece of module data in *recorded* whose last change the runtime saw
    left another value than the one read. From the record alone: nothing
    is hashed again."""
    for kind, parts in (("env", recorded.env), ("mod", recorded.mod)):
        for label, digest in parts:
            write = record.writes.get(f"{kind}:{label}")
            if write is not None and write.digest != digest:
                yield label, write.code


def settings_changed_above(
    trace: list,
    required_inputs: Iterable[str],
    record: ReadRecord | None,
    in_notebook: Callable[[str], bool] | None,
) -> list[SettingChanged]:
    """The statements the cell builds on that read a setting a statement
    above them in the notebook changed after they ran (`SettingChanged`).

    Only on evidence: the last change the runtime saw to what the statement
    read (``ReadRecord.writes``) left another value than the one it read
    (``ReadRecord.read_by_code``), and the statement that made it stands
    above the reader. A run from the top reads the new value there, and so
    does the simulation's key of the reader (``recorded_reads.choose``), so
    the repair re-runs it for the cell: the cell gets the Run All answer, not
    what a plain kernel kept. Cheap: one dict lookup per statement of the
    trace, and nothing hashed."""
    if record is None or not record.read_by_code or not record.writes or not trace:
        return []
    readers = [i for i, entry in enumerate(trace) if entry.stmt_code in record.read_by_code]
    if not readers:
        return []
    needed = _needed_by(trace, required_inputs)
    found = []
    for i in readers:
        if i not in needed:
            continue
        entry = trace[i]
        for label, writer in _changed_reads(record.read_by_code[entry.stmt_code], record):
            if in_notebook is not None and not in_notebook(writer):
                continue
            made = strip_markers(writer).strip()
            above = next((k for k in range(i) if strip_markers(trace[k].stmt_code).strip() == made), None)
            if above is None:
                continue
            found.append(SettingChanged(entry.stmt_code, entry.cell, label, writer, trace[above].cell))
            break
    return found


def _setting_name(label: str) -> str:
    return label.split(":", 1)[-1]


def warn_setting_changed_above(changed: SettingChanged, rerun: bool, current_cell_idx: int) -> None:
    """NOTEBOOK-SETTING-ABOVE for *changed*. *rerun*: the repair
    re-runs the reader, which reads the new value as a run from the top
    does; otherwise the cell builds on what it gave on the old one, as a
    plain kernel does."""
    reader = _first_line(changed.reader)
    reader_at = f" in cell {changed.reader_cell + 1}" if changed.reader_cell >= 0 else ""
    writer_at = f" in cell {changed.writer_cell + 1}" if changed.writer_cell >= 0 else ""
    setting = _setting_name(changed.setting)
    head = f"{reader!r}{reader_at} read {setting!r} before {_first_line(changed.writer)!r}{writer_at}, above it, changed it"
    cell = f"cell {current_cell_idx + 1}"
    if rerun:
        what = (
            f"{head}, and cash re-ran it for {cell} on the new value, as a run from the top reads it. "
            f"A plain kernel running {cell} keeps what it gave before, and had its result been stored, cash "
            "would have given the cell that"
        )
    else:
        what = (
            f"{head}, and {cell} builds on what it gave on the old value, as a plain kernel does, not on what a "
            "run from the top gives. Where cash has to rebuild that value and nothing was stored, it re-runs the "
            "statement on the new value instead"
        )
    start = f"cell {changed.writer_cell + 1}" if changed.writer_cell >= 0 else "the cell that changes it"
    fix = f"run the notebook from the top, or from {start} down, so every cell reads {setting!r} as a run from the top does."
    log_diagnostic(logger, "NOTEBOOK-SETTING-ABOVE", what, fix)
    warn_diagnostic(CashWarning, "NOTEBOOK-SETTING-ABOVE", what, fix, location=("<cash>", current_cell_idx + 1))
