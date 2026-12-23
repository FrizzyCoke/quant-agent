"""What the researcher is shown of earlier research, when it is shown any.

By default a session starts from scratch: the researcher sees its own
workspace's log and nothing else. Two switches change that, and this module
is what they switch on.

* ``--recall`` writes what the library (``agent.library``) holds of earlier
  research into ``memory/`` in the sandbox: every configuration with its dev
  result, the notes earlier sessions left, and the code of each run. The
  kickoff message opens with a short account of it.
* ``--references`` copies the reading list in ``agent/references/`` into
  ``references/`` in the sandbox.

Every session also gets ``examples/``: the example strategy files in
``agent/examples/``, which show how a model of the researcher's own is
written. They say nothing about any result.

Everything here is made from the library, which holds dev results and no
validation results, so nothing a session is shown can carry one. Both folders
are the harness's: they are made afresh for every session, and cleared away
when the switch is off.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .book import baseline_label
from .config import BLEND_MODEL, EXAMPLES_FOLDER, RECALL_FOLDER, REFERENCES_FOLDER
from .library import (
    MAX_ERROR_CHARS,
    Memory,
    Past,
    book_of_dataset,
    book_words,
    dataset_line,
    earlier_way_note,
    finite,
    flat,
    fmt,
    settings_line,
    sources,
)
from .modelspec import missing_packages
from .session import Session

# How much of the library one session's researcher is shown.
MAX_TRIED_ROWS = 60
MAX_NOTES_SHOWN = 80
MAX_DIGEST_ROWS = 8

REFERENCES_SOURCE = Path(__file__).resolve().parent / "references"
EXAMPLES_SOURCE = Path(__file__).resolve().parent / "examples"


def example_files() -> list[Path]:
    """The example strategy files that can run here, by name.

    One that imports a package that is not installed (PyTorch is optional) is
    left out: the researcher could not train it.
    """
    usable = []
    for source in sorted(EXAMPLES_SOURCE.glob("*.py")):
        if not missing_packages(source.read_text(encoding="utf-8")):
            usable.append(source)
    return usable


def code_file(past: Past) -> str:
    """Where a run's code is put in the sandbox when the researcher is shown the library."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in past.label)
    return f"{RECALL_FOLDER}/strategies/{safe}_{past.run_id}.py"


def _groups(memory: Memory) -> list[tuple[str, dict[str, Any], bool, list[Past]]]:
    """Earlier runs by workspace and dataset, in order of first run."""
    found: dict[tuple[str, str], list[Past]] = {}
    for past in memory.past:
        found.setdefault((past.workspace, str(past.run.get("data_tag"))), []).append(past)
    return [
        (group[0].label, group[0].dataset, group[0].same_data, group) for group in found.values()
    ]


# What to make of results from the other kind of book, by the book they were made with.
OTHER_BOOK = {
    "long_short": (
        "These runs were traded as a long-short book: the upper half of the ranking bought, "
        "the lower half sold short, the market's own move cancelled out. Yours is a buy-only "
        "book, which carries the market's rise, so a Sharpe ratio there and one here are on "
        "different scales. Read each lead over its own baseline as evidence about the idea."
    ),
    "long_only": (
        "These runs were traded as a buy-only book, which carries the market's own rise. "
        "Yours is a long-short book, where that is cancelled out, so a Sharpe ratio there "
        "and one here are on different scales. Read each lead over its own baseline (there: "
        "the market) as evidence about the idea."
    ),
}


def _where(same_data: bool) -> str:
    return "the same data as this session's" if same_data else "other data than this session's"


def _code_cell(past: Past) -> str:
    if past.run.get("code"):
        return code_file(past)
    return "none: a blend of other runs" if past.run.get("model") == BLEND_MODEL else "not kept"


def render_tried(memory: Memory) -> str:
    """Every earlier configuration and its dev result, as text for the researcher."""
    metric = memory.metric
    verdicts = memory.verdicts()
    lines = [
        "# What earlier research tried",
        "",
        "Written by the harness from the library, at the start of this session. Dev results "
        "only. A result on other data than this session's is evidence about the idea, not a "
        "number to hold yours against: compare each lead with the baseline of its own table.",
        "",
    ]
    if not memory.past:
        lines += ["Nothing is on file yet.", ""]
    for label, dataset, same_data, group in _groups(memory):
        lines += [f"## {label}: {_where(same_data)}", "", f"Data: {dataset_line(dataset)}.", ""]
        if group[0].other_book:
            lines += [OTHER_BOOK[book_of_dataset(dataset)], ""]
        if group[0].earlier_way:
            lines += [
                "These runs were " + earlier_way_note(dataset) + ". That window is the last "
                "part of dev as you are scored on it now. Your results cover every dev period, "
                "with the model fitted again before each, so the numbers below cannot be set "
                "against yours: read them as evidence about an idea on that one window.",
                "",
            ]
        baseline = memory.baseline_of(group[0])
        if baseline is not None:
            lines += [
                f"The baseline there ({baseline_label(baseline.run)}, {baseline.run_id}): dev "
                f"{metric} "
                f"{fmt(baseline.metric(metric))}.",
                "",
            ]
        tries = [p for p in group if not p.baseline and p.metric(metric) is not None]
        tries.sort(key=lambda p: p.metric(metric), reverse=True)
        if tries:
            lines += [
                f"| Run | Dev {metric} | Lead over its baseline | Paired t | IC | Turnover | "
                "Model and settings | Hypothesis | It held? | Code |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        for past in tries[:MAX_TRIED_ROWS]:
            base = baseline.metric(metric) if baseline is not None else None
            lead = past.metric(metric) - base if base is not None else None
            test = past.run.get("dev_test") or {}
            lines.append(
                f"| {past.run_id} | {fmt(past.metric(metric))} | {fmt(lead, 2, True)} | "
                f"{fmt(finite(test.get('tstat')), 2)} | {fmt(past.metric('ic'), 4)} | "
                f"{fmt(past.metric('turnover'), 1)} | {flat(settings_line(past.run), 200)} | "
                f"{flat(past.run.get('hypothesis'), 300)} | "
                f"{verdicts.get((past.workspace, past.run_id), 'not said')} | "
                f"{_code_cell(past)} |"
            )
        if len(tries) > MAX_TRIED_ROWS:
            lines.append(f"(and {len(tries) - MAX_TRIED_ROWS} lower-ranked configurations)")
        if tries:
            lines.append("")
        flagged = [p for p in group if (p.run.get("dev") or {}).get("valid") is False]
        for past in flagged[-10:]:
            flags = (past.run.get("dev") or {}).get("flags") or []
            lines.append(
                f"- {past.run_id} was flagged invalid by the referee ({flat(flags, 200)}): "
                f"{flat(past.run.get('hypothesis'), 200)}"
            )
        failed = [p for p in group if p.run.get("status") == "failed"]
        for past in failed[-10:]:
            lines.append(
                f"- {past.run_id} failed or was rejected ({flat(settings_line(past.run), 80)}): "
                f"{flat(past.run.get('error'), MAX_ERROR_CHARS)}"
            )
        if flagged or failed:
            lines.append("")
    return "\n".join(lines)


def render_notes(memory: Memory) -> str:
    """The notes earlier sessions left, oldest first, as text for the researcher."""
    lines = [
        "# Notes from earlier research",
        "",
        "Written by earlier researcher sessions as they worked: their reasoning, not verified "
        "results. A run id belongs to the workspace named with it (see tried.md).",
        "",
    ]
    if not memory.notes:
        lines += ["No notes are on file.", ""]
    shown = memory.notes[-MAX_NOTES_SHOWN:]
    if len(memory.notes) > len(shown):
        lines += [f"(the {len(memory.notes) - len(shown)} oldest notes are not shown)", ""]
    for note in shown:
        ref = f" {note['run_id']}" if note.get("run_id") else ""
        if note.get("verdict"):
            ref += f", hypothesis {note['verdict']}"
        lines.append(f"- {str(note.get('ts', ''))[:10]} [{note.get('label')}{ref}]: {note['text']}")
    lines.append("")
    return "\n".join(lines)


def digest(session: Session) -> str:
    """The short account of earlier research that opens a session with ``--recall``."""
    memory: Memory = session.memory
    metric = memory.metric
    scored = memory.scored()
    if not scored and not memory.notes:
        return "The library holds no earlier research that bears on this session."
    lines = [
        f"{len(scored)} run(s) were scored on dev over these same years in earlier research "
        f"({sources(memory) or 'none'}). Best there by dev {metric}, with the lead over the "
        "baseline of its own data:"
    ]
    # Runs of this session's kind of book first: the others' numbers are on another scale.
    best = sorted(scored, key=lambda p: (not p.other_book, p.metric(metric)), reverse=True)
    for past in best[:MAX_DIGEST_ROWS]:
        baseline = memory.baseline_of(past)
        base = baseline.metric(metric) if baseline is not None else None
        lead = f", lead {fmt(past.metric(metric) - base, 2, True)}" if base is not None else ""
        test = finite((past.run.get("dev_test") or {}).get("tstat"))
        how = ", scored the earlier way" if past.earlier_way else ""
        if past.other_book:
            how += f", {book_words(book_of_dataset(past.dataset))}"
        lines.append(
            f"- {past.label} {past.run_id} ({'this' if past.same_data else 'other'} data{how}): "
            f"{flat(settings_line(past.run), 80)}, {metric} {fmt(past.metric(metric))}{lead}"
            + (f", paired t {test:.2f}" if test is not None else "")
            + f" | {flat(past.run.get('hypothesis'), 160)}"
        )
    others = [p for p in scored if p.other_book]
    if others:
        lines.append(
            f"{len(others)} of these runs were made with the other kind of book. "
            + OTHER_BOOK[book_of_dataset(others[0].dataset)]
        )
    older = memory.scored_the_earlier_way()
    if older:
        lines.append(
            f"{len(older)} of these runs were {earlier_way_note(older[0].dataset)}. Their "
            "numbers are for that one window, the last part of dev as it is now, and are not "
            "comparable with a result over all of your dev periods."
        )
    lines.append(
        f"All of it, with the failures, is in {RECALL_FOLDER}/tried.md. The notes those "
        f"sessions left are in {RECALL_FOLDER}/notes.md, and the code of each run is in "
        f"{RECALL_FOLDER}/strategies/."
    )
    return "\n".join(lines)


# A folder the harness wrote carries this file. One that does not is the
# researcher's own, whatever its name, and is never deleted.
MARK = ".written-by-the-harness"


def _clear(folder: Path) -> None:
    """Remove a folder the harness wrote for an earlier session."""
    if (folder / MARK).is_file():
        shutil.rmtree(folder, ignore_errors=True)


def _claim(folder: Path) -> None:
    """Make ``folder`` anew for this session, moving aside one the researcher made itself."""
    _clear(folder)
    if folder.exists():
        kept, number = folder.with_name(f"{folder.name}_own"), 2
        while kept.exists():
            kept, number = folder.with_name(f"{folder.name}_own_{number}"), number + 1
        folder.rename(kept)
    folder.mkdir(parents=True)
    (folder / MARK).write_text("Rewritten for every session. Changes here are lost.\n")


def prepare_sandbox(session: Session) -> list[str]:
    """Write, or clear away, the folders the harness keeps in the sandbox.

    They are the harness's and are made afresh for every session, so that a
    session started without ``--recall`` does not find what an earlier one in
    the same workspace was shown. Returns what was written, for the console.
    """
    cfg = session.config
    written = []
    recall_dir = cfg.sandbox_dir / RECALL_FOLDER
    _clear(recall_dir)
    memory: Memory | None = session.memory
    if cfg.recall and memory is not None:
        _claim(recall_dir)
        (recall_dir / "strategies").mkdir()
        (recall_dir / "tried.md").write_text(render_tried(memory), encoding="utf-8")
        (recall_dir / "notes.md").write_text(render_notes(memory), encoding="utf-8")
        for past in memory.past:
            if past.run.get("code") and not past.baseline:
                target = cfg.sandbox_dir / code_file(past)
                target.write_text(str(past.run["code"]), encoding="utf-8")
        written.append(f"{RECALL_FOLDER}/ ({len(memory.scored())} earlier runs scored on dev)")
    references_dir = cfg.sandbox_dir / REFERENCES_FOLDER
    _clear(references_dir)
    if cfg.references:
        _claim(references_dir)
        names = []
        for source in sorted(REFERENCES_SOURCE.glob("*.md")):
            shutil.copyfile(source, references_dir / source.name)
            names.append(source.name)
        written.append(f"{REFERENCES_FOLDER}/ ({', '.join(names) or 'empty'})")
    examples_dir = cfg.sandbox_dir / EXAMPLES_FOLDER
    examples = example_files()
    _clear(examples_dir)
    if examples:
        _claim(examples_dir)
        for source in examples:
            shutil.copyfile(source, examples_dir / source.name)
        written.append(f"{EXAMPLES_FOLDER}/ ({', '.join(source.name for source in examples)})")
    return written
