"""Which input data actually helps: one run, trained again with a group of inputs scrambled.

    python -m agent.ablation --workdir runs/long1
    python -m agent.ablation --workdir runs/long1 --run r007 --repeats 3

A session can give its strategies more than prices: company financials,
company events, insider trades, sector and industry, announcement scores.
More inputs are more ways to fit noise, so it is worth knowing which of them
the chosen model really leans on. This command answers that for one run of a
workspace (the best on dev unless ``--run`` names one), without a researcher
and without a language model:

1. It trains the run again exactly as it was, on the same data (the
   **control**). That should give the logged result back; whether it did is
   in the report.
2. For each group of inputs it trains the run again from scratch, for every
   dev period, on a copy of the data in which that group says nothing: every
   company is handed the values another company had on the same day (see
   ``donor_rows``). The columns keep their names, their gaps and the look of
   their numbers, so the strategy code runs unchanged, but they no longer
   tell one company from another. Once more with every group scrambled at
   once, which leaves the model its prices alone.
3. The referee scores every variant on **dev**, with the trade rules of the
   run, and the report shows how far each result falls below the control's,
   period by period, with a paired test of whether the fall is larger than
   noise (``referee.significance.average_lead_test``), corrected for the
   number of comparisons made (Holm).

The model is trained again because the question is "what if this input had
never been there". Scrambling an input for a model that was trained with it
(permutation importance) answers another one, and overstates inputs the
model could have replaced with others.

What it holds to
----------------

* **Dev only.** Every training process is given the dev phase and nothing
  else: the runner drops everything after dev before strategy code runs, no
  model is fitted for a validation period, no validation score is made, read
  or scored, and the sealed test period is out of reach as always.
* **Nothing here can be picked.** A variant is not a run: it has no run id,
  it is not in the research log's runs, the shortlist, a blend or the
  library's runs, and its numbers are kept in the harness's state folder and
  in the report for the human. The researcher never sees any of it.
* **Every variant is counted.** A table like this is made to choose which
  inputs the next search gets, and that is a choice made on dev. So each
  variant the referee scored is recorded in the research log (an event that
  is counted, not a run), carried into the library, and added to the number
  of tries the report and the auditor allow for.

What it cannot tell
-------------------

* A group with no clear effect is not shown to be useless: the test says how
  small a fall it could have seen. Two groups that carry the same
  information can each be taken out without loss while both together cannot;
  the row with everything scrambled is there for that.
* It is about one configuration. Another model might use the same inputs
  better or worse.
* The scrambled columns are still there, as noise the model has to learn to
  ignore, where a search without the group would not have them at all. That
  costs the variant a little, so the fall is, if anything, overstated.
* What a day's values say about the market as a whole survives the scramble
  (every company's values are still that day's). Scores are ranked within a
  day, so this matters little for picking stocks, but a model that reads a
  group only through such whole-market figures shows as unchanged.
* The run was chosen for its dev result, and the falls are measured on the
  same dev periods. Part of what a chosen model gains from any input is
  chance that happened to pay on dev, and scrambling the input takes that
  away too. So falls lean towards "helps" (the report gives the scale: what
  the best of that many tries gets from luck alone). More draws do not cure
  this: every draw is compared with the one control.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import sys
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from referee.evaluate import read_daily_returns
from referee.significance import average_lead_test

from .blend import EXACT_WEIGHTS
from .blendmath import blend_scores
from .book import LONG_SHORT_PLAIN, is_market, rules_text
from .column_groups import SPECS
from .config import COLUMN_GROUPS, AgentConfig
from .interfaces import BackendError
from .library import attach, earlier_search, file_workspace
from .noise import luck_allowance
from .paired import typical_lead_error
from .research_log import (
    ABLATION_EVENT,
    ResearchLog,
    RunRecord,
    ablation_key,
    ablation_tries,
    latest_baseline,
    on_data,
    ranked,
)
from .runner import (
    DEV_PREDICTIONS,
    OLD_ID_ORDER,
    PRICE_COLUMNS,
    UNIVERSE_COLUMN,
    smooth_scores,
)
from .session import Session
from .settings import SettingsError, env_file, find_settings, load_settings
from .strategy_check import StrategyError, check_source
from .training import _run_phase, dev_job, isolation_setting, load_predictions, ticker_seed

# Where the variants live, inside the harness's state folder: out of reach of
# the researcher's file tools and of strategy code, like the runs themselves.
FOLDER = "ablation"
RESULT_FILE = "result.json"
# A change in how a variant is made or scored that makes stored ones stale.
VERSION = 1

CONTROL = "control"
# The variant with every group scrambled at once.
ALL = "all"
ALL_LABEL = "all of the above at once"

# A fall is called clear of noise when a gap this unlikely, in either
# direction, would be seen in fewer than this share of histories, after
# allowing for the number of comparisons in the table.
CLEAR_P_VALUE = 0.05
# Control scores that differ from the logged run's by less than this are the same.
SAME_SCORES = 1e-9
# What a call to the referee can fail with, besides an interrupt.
SCORING_ERRORS = (BackendError, ValueError, OSError, KeyError, RuntimeError)
SAME_SHARPE = 1e-6

# The groups of columns that are worth telling apart inside one switch: the
# events switch brings three kinds of data. (key, label, which columns.)
_SECTOR_COLUMNS = ("sector", "industry")
# The columns of the price table itself. Never scrambled: the result is measured on them.
_PRICE_TABLE = frozenset({*PRICE_COLUMNS, "volume", "dollar_volume", UNIVERSE_COLUMN})
SPLIT: dict[str, tuple[tuple[str, str, Any], ...]] = {
    "events": (
        ("insiders", "insider trades", lambda name: name.startswith("insider_")),
        ("industries", "sector and industry", lambda name: name in _SECTOR_COLUMNS),
    ),
}

VERDICT_HELPS = "helps"
VERDICT_HURTS = "hurts"
VERDICT_MIXED = "mixed"
VERDICT_UNCLEAR = "no clear effect"
VERDICT_UNUSED = "not used"
VERDICT_FAILED = "could not be measured"


class AblationError(ValueError):
    """The ablation cannot be made as asked. Nothing was trained or scored."""


# --- the parts of the data -------------------------------------------------------
@dataclass(frozen=True)
class Part:
    """A group of input columns that is taken out together."""

    key: str  # how it is named on the command line
    label: str  # how it is called in the report
    group: str  # the switch that brings it (agent.column_groups)
    columns: tuple[str, ...]


def group_columns(session: Session) -> dict[str, list[str]]:
    """The columns each group of this session's panel brought, by the name of its switch.

    From the groups' own descriptions when they account for every column
    beside the prices. A cache can have been built with columns a description
    does not name; then the data layer's table of each group is asked (a few
    rows of one ticker, which on a large cache still reads the whole file).
    """
    panel = session.prices()
    held = [str(name) for name in panel.columns]
    groups = session.backend.active_groups(session.config.column_groups())
    described = {
        group.spec.key: [name for name in held if name in group.columns] for group in groups
    }
    named = {name for columns in described.values() for name in columns}
    if all(name in named or name in _PRICE_TABLE for name in held):
        return described
    last_day, ticker = panel.index[-1]
    start = (pd.Timestamp(last_day) - pd.Timedelta(days=30)).date().isoformat()
    end = pd.Timestamp(session.splits.validation_end).date().isoformat()
    found: dict[str, list[str]] = {}
    for group in groups:
        table = group.load_fn(tickers=[ticker], start=start, end=end)
        names = {str(name) for name in table.columns}
        found[group.spec.key] = [name for name in held if name in names]
    return found


def parts_of(session: Session) -> list[Part]:
    """The parts the data of this session can be taken apart into, in a fixed order."""
    parts: list[Part] = []
    for key, columns in group_columns(session).items():
        left = list(columns)
        cut: list[Part] = []
        for part_key, label, belongs in SPLIT.get(key, ()):
            own = [name for name in left if belongs(name)]
            if own:
                cut.append(Part(part_key, label, key, tuple(own)))
                left = [name for name in left if name not in own]
        if left:
            parts.append(Part(key, SPECS[key].label, key, tuple(left)))
        parts += cut
    return parts


def part_choices() -> tuple[str, ...]:
    """Every name ``--only`` can take, whatever a workspace's data holds."""
    names: list[str] = []
    for key in COLUMN_GROUPS:
        names.append(key)
        names += [part_key for part_key, _, _ in SPLIT.get(key, ())]
    return (*names, ALL)


# --- scrambling ------------------------------------------------------------------
def donor_rows(
    index: pd.MultiIndex, listed: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """For each row of a (date, ticker) panel, the row it takes its values from.

    Every ticker is given a place in one random circle. On a day, a row takes
    the values of the next ticker round the circle that has a row that day
    (among the rows on the tradable list for a row on it, among the others
    for a row off it). So:

    * each day's values are dealt out again among that day's rows, one to
      one: every value is still there, the gaps are as many, and nothing is
      from another day;
    * a company keeps the same donor for as long as both are there, so what
      it is handed over time is one other company's history, which code that
      looks at changes over time can still work with;
    * which company a row's values come from has nothing to do with the
      company itself.

    A row that is alone in its day and list keeps its own values.
    """
    tickers, _ = pd.factorize(index.get_level_values("ticker"))
    place = rng.permutation(int(tickers.max()) + 1)[tickers]
    days, _ = pd.factorize(index.get_level_values("date"))
    side = np.zeros(len(index), dtype="int8") if listed is None else listed.astype("int8")
    order = np.lexsort((place, side, days))
    group = days[order].astype("int64") * 2 + side[order]
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(order)]
    following = np.arange(1, len(order) + 1)
    following[ends - 1] = starts  # the last of a day takes from the first
    donor = np.empty(len(order), dtype="int64")
    donor[order] = order[following]
    return donor


def part_rng(seed: int, draw: int, part: Part) -> np.random.Generator:
    """The random draw of one part: the same whatever else is scrambled with it."""
    return np.random.default_rng([int(seed), int(draw), zlib.crc32(part.key.encode())])


@contextlib.contextmanager
def scrambled(
    panel: pd.DataFrame, parts: list[Part], seed: int, draw: int
) -> Iterator[pd.DataFrame]:
    """``panel`` with the columns of ``parts`` dealt out again, for as long as the block runs.

    The panel is changed in place and put back afterwards, exactly, whatever
    happens inside: a copy of a panel of 1,500 stocks with every group of
    columns would take gigabytes.
    """
    listed = None
    if UNIVERSE_COLUMN in panel.columns:
        listed = panel[UNIVERSE_COLUMN].to_numpy(dtype=bool, na_value=False)
    kept: dict[str, Any] = {}
    try:
        for part in parts:
            donor = donor_rows(panel.index, listed, part_rng(seed, draw, part))
            for name in part.columns:
                kept[name] = panel[name].copy()
                panel[name] = kept[name].to_numpy()[donor]
        yield panel
    finally:
        for name, values in kept.items():
            panel[name] = values


# --- what is ablated ---------------------------------------------------------------
@dataclass
class Target:
    """The run the question is about, and how its scores are made."""

    record: RunRecord
    # The runs whose code makes the scores: the run itself, the run whose
    # scores it trades by other rules, or the members of a blend.
    members: list[RunRecord]
    code: dict[str, str]  # member run id -> its strategy source
    # For a blend: the weights the harness chose for each dev period when the
    # blend was made. They are used as they stand, never chosen again.
    weights: list[tuple[tuple[pd.Timestamp, pd.Timestamp], dict[str, float]]] | None = None
    normalise: str = "rank"
    smooth_halflife: float = 0.0
    # Whether those weights are on record in full, or rounded (a blend made
    # before they were kept in full; its control can differ in the last digits).
    exact_weights: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def is_blend(self) -> bool:
        return self.weights is not None

    def describe(self) -> str:
        record = self.record
        if self.is_blend:
            what = f"a blend of {', '.join(m.run_id for m in self.members)}"
        else:
            member = self.members[0]
            what = f"{member.model} on {member.strategy_file}"
        if record.based_on and record.based_on != record.run_id:
            what += f" (the scores of {record.based_on}, traded by other rules)"
        return what


def default_run(session: Session) -> RunRecord:
    """The run to ask about when none is named: the one a shortlist would put first."""
    from .shortlist import contenders

    found, _ = contenders(session)
    if found:
        return found[0]
    runs = on_data(session.log.runs(), session.data_tag())
    order = [r for r in ranked(runs, session.config.rank_by) if not r.baseline]
    if not order:
        raise AblationError(
            f"{session.config.workdir} has no run with a valid dev result on this data, so "
            "there is nothing to take apart. Run a research session first."
        )
    return order[0]


def _stored_code(session: Session, record: RunRecord) -> tuple[str, bool]:
    """A run's code as it was kept, and whether it is provably the code that ran."""
    from .rerun import SNAPSHOT, _fingerprints

    path = session.config.runs_dir / record.run_id / SNAPSHOT
    if not path.is_file():
        raise AblationError(
            f"the code of {record.run_id} was not kept ({path} is missing), so it cannot be "
            "trained again"
        )
    code = path.read_text(encoding="utf-8", errors="replace")
    return code, record.fingerprint in _fingerprints(record, code)


def resolve(session: Session, run_id: str | None) -> Target:
    """Find the run and everything needed to make its scores again."""
    runs = on_data(session.log.runs(), session.data_tag())
    if run_id is None:
        record = default_run(session)
    else:
        record = runs.get(run_id)
        if record is None:
            everywhere = session.log.runs()
            if run_id in everywhere:
                raise AblationError(
                    f"{run_id} was made on other data than this command selects (a new "
                    "download of the prices, another version of the code, or other data "
                    "settings), so it cannot be trained again like for like"
                )
            known = [r.run_id for r in runs.values() if r.status == "trained" and not r.baseline]
            raise AblationError(
                f"{session.config.workdir} has no run {run_id!r}. Its trained runs on this "
                f"data: {', '.join(known[-15:]) or 'none'}"
            )
    if record.status != "trained":
        raise AblationError(
            f"{record.run_id} failed in training, so there is nothing to take apart"
        )
    if record.baseline or is_market(record):
        raise AblationError(
            f"{record.run_id} is the baseline. It is the bar, not a model that was chosen: "
            "name a run of the search with --run"
        )
    if not record.valid:
        raise AblationError(
            f"{record.run_id} has no valid dev result (not scored yet, or flagged by the "
            "referee), so there is nothing to measure a fall from"
        )
    owner = runs.get(record.based_on or "") or record
    target = Target(record=record, members=[owner], code={})
    info = owner.blend
    if info is not None:
        members = [runs.get(str(name)) for name in info.get("members") or []]
        periods = info.get("periods") or []
        if not members or any(m is None or m.status != "trained" for m in members) or not periods:
            raise AblationError(
                f"{owner.run_id} is a blend whose members or weights are not on record, so it "
                "cannot be made again"
            )
        target.members = [m for m in members if m is not None]
        target.weights = [
            (
                (pd.Timestamp(part["start"]), pd.Timestamp(part["end"])),
                {
                    str(name): float(weight)
                    for name, weight in (
                        part.get(EXACT_WEIGHTS) or part.get("weights") or {}
                    ).items()
                },
            )
            for part in periods
        ]
        target.exact_weights = all(part.get(EXACT_WEIGHTS) for part in periods)
        target.normalise = str(owner.params.get("normalise") or "rank")
        target.smooth_halflife = float(owner.smooth_halflife or 0.0)
        # A member the blend gave no weight in any period makes none of its scores.
        used = {name for _, weights in target.weights for name, w in weights.items() if w > 0}
        target.members = [m for m in target.members if m.run_id in used]
        target.notes.append(
            "The run is a blend. Each of its members was trained again, and they were combined "
            "with the weights the harness chose for each dev period when the blend was made. "
            "The weights were not chosen again."
        )
    for member in target.members:
        code, matches = _stored_code(session, member)
        try:
            check_source(code)
        except StrategyError as exc:
            raise AblationError(
                f"the stored code of {member.run_id} is refused by today's checks: {exc}"
            ) from exc
        target.code[member.run_id] = code
        if not matches:
            target.notes.append(
                f"The stored code of {member.run_id} could not be matched with the fingerprint "
                "in the log, which a log from an earlier version of this program can cause. It "
                "was used as it was stored."
            )
    return target


# --- making and scoring a variant --------------------------------------------------
def _read_scores(path: Path) -> pd.Series:
    """Scores as a training process stores them, indexed by (date, ticker)."""
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["date", "ticker", "score"]:
        raise ValueError(f"unexpected prediction columns in {path}: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce").astype("float64")
    return frame.set_index(["date", "ticker"])["score"].sort_index()


def _key(*parts: Any) -> str:
    text = json.dumps([VERSION, *parts], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


@dataclass
class Variant:
    """The run made once more: as it was (the control), or with parts scrambled."""

    name: str  # the folder it is kept in
    part: str  # CONTROL, a part's key, or ALL
    draw: int
    parts: list[Part]
    scores: pd.Series | None = None
    book: dict[str, Any] | None = None  # the referee's result with the run's trade rules
    rank: dict[str, Any] | None = None  # the same scores as the plain long-short book
    error: str | None = None
    # Its scores are the control's: what these columns say about single
    # companies makes no difference to the model.
    unchanged: bool = False
    seconds: float = 0.0
    trained: int = 0  # training processes run for it now (0 when all were on file)


class Study:
    """One ablation of one run: where its files are, and how a variant is made."""

    def __init__(self, session: Session, target: Target, seed: int, say: Any = None) -> None:
        self.session = session
        self.target = target
        self.seed = int(seed)
        self.say = say or (lambda text: None)
        self.folder = session.config.state_dir / FOLDER / target.record.run_id
        self.data_tag = session.data_tag()
        self.rules = session.rules_for(target.record.trade_rules)
        # The book that says how well the scores rank all stocks, whatever the
        # session trades: the referee's own, long the upper half and short the lower.
        self.rank_rules = dict(LONG_SHORT_PLAIN)
        self.same_book = self.rules is None or self.rules == self.rank_rules
        # Read once, before anything is trained or counted: a misspelt value
        # of QUANT_AGENT_ISOLATION ends the command, it does not fail every variant.
        self.isolation = isolation_setting()

    # -- training ---------------------------------------------------------------
    def _member_key(self, member: RunRecord, variant: Variant) -> str:
        # The control has no scramble, so no seed: it is trained once, whatever
        # seeds the command is given later.
        draw = [self.seed, variant.draw] if variant.parts else []
        return _key(
            "scores",
            member.fingerprint,
            self.target.code[member.run_id],
            self.data_tag,
            [(part.key, list(part.columns)) for part in variant.parts],
            draw,
        )

    def _member_scores(self, member: RunRecord, variant: Variant, panel_file: Path) -> pd.Series:
        """One member's dev scores for one variant: from file, or from a training process."""
        cfg = self.session.config
        out_dir = self.folder / variant.name / member.run_id
        key = self._member_key(member, variant)
        stored = out_dir / DEV_PREDICTIONS
        if _read_json(out_dir / "done.json").get("key") == key and stored.is_file():
            return _read_scores(stored)
        # A folder that cannot be cleared (a file still held open, on Windows)
        # is written over: what counts is the key written at the end.
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in (out_dir / "done.json", stored):
            with contextlib.suppress(OSError):
                stale.unlink(missing_ok=True)
        if stored.exists():
            raise OSError(f"{stored} is left from an earlier run and cannot be removed")
        code = self.target.code[member.run_id]
        snapshot = out_dir / "strategy.py"
        snapshot.write_text(code, encoding="utf-8")
        job = dev_job(
            self.session,
            prices_path=panel_file,
            strategy_path=snapshot,
            out_dir=out_dir,
            model=member.model,
            params=dict(member.params),
            target=member.target,
            horizon=int(member.horizon),
            smooth_halflife=float(member.smooth_halflife),
            isolation=self.isolation,
            # The order the run's rows had when it was trained: a run from
            # before hidden ids were keyed has the order of that time.
            id_order=str((member.train or {}).get("id_order") or OLD_ID_ORDER),
        )
        # The ticker labels the run had: the same rows in the same order.
        result, duration = _run_phase(job, cfg.train_timeout_s, ticker_seed(self.session, code))
        variant.seconds += duration
        variant.trained += 1
        # The folder was writable for the strategy code: put the snapshot back.
        snapshot.write_text(code, encoding="utf-8")
        if not result.get("ok") or not stored.is_file() or stored.is_symlink():
            error = str(result.get("error") or "training failed without an error message")
            raise RuntimeError(f"{member.run_id}: {error.strip().splitlines()[0][:400]}")
        scores = _read_scores(stored)
        (out_dir / "done.json").write_text(json.dumps({"key": key}), encoding="utf-8")
        return scores

    def _combine(self, by_member: dict[str, pd.Series]) -> pd.Series:
        target = self.target
        if not target.is_blend:
            return by_member[target.members[0].run_id].rename("score")
        mixed = blend_scores(by_member, target.weights, target.normalise)
        return smooth_scores(mixed, target.smooth_halflife).rename("score")

    def make(self, variant: Variant, panel: pd.DataFrame) -> None:
        """Fill in ``variant.scores``, or ``variant.error``. Never raises for a failed training."""
        target = self.target
        need = [m for m in target.members if not self._on_file(m, variant)]
        try:
            if not need:
                by_member = {
                    m.run_id: self._member_scores(m, variant, Path()) for m in target.members
                }
            elif not variant.parts:
                by_member = self._train_members(variant, self.session.prices_file())
            else:
                panel_file = self.folder / "data" / f"{variant.name}.parquet"
                panel_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with scrambled(panel, variant.parts, self.seed, variant.draw) as changed:
                        changed.to_parquet(panel_file)
                    by_member = self._train_members(variant, panel_file)
                finally:
                    # Never let a file that cannot be deleted right now hide
                    # what happened: it is cleared when the next command starts.
                    with contextlib.suppress(OSError):
                        panel_file.unlink(missing_ok=True)
            variant.scores = self._combine(by_member)
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            variant.error = f"{type(exc).__name__}: {exc}"[:600]

    def _on_file(self, member: RunRecord, variant: Variant) -> bool:
        out_dir = self.folder / variant.name / member.run_id
        key = self._member_key(member, variant)
        return (
            _read_json(out_dir / "done.json").get("key") == key
            and (out_dir / DEV_PREDICTIONS).is_file()
        )

    def _train_members(self, variant: Variant, panel_file: Path) -> dict[str, pd.Series]:
        found = {}
        for member in self.target.members:
            if len(self.target.members) > 1:
                self.say(f"    member {member.run_id} ({member.model})")
            found[member.run_id] = self._member_scores(member, variant, panel_file)
        return found

    # -- scoring ----------------------------------------------------------------
    def _score_files(self, variant: Variant) -> tuple[str, list[Path]]:
        folder = self.folder / variant.name
        digest = hashlib.sha256()
        digest.update(pd.util.hash_pandas_object(variant.scores, index=True).to_numpy().tobytes())
        key = _key("scored", self.data_tag, digest.hexdigest(), self.rules, self.rank_rules)
        files = [folder / "book.parquet"] + ([] if self.same_book else [folder / "rank.parquet"])
        return key, files

    def is_scored(self, variant: Variant) -> bool:
        """Whether the referee's result for these very scores is on file."""
        key, files = self._score_files(variant)
        on_file = _read_json(self.folder / variant.name / "scored.json")
        return on_file.get("key") == key and all(path.is_file() for path in files)

    def score(self, variant: Variant) -> bool:
        """Have the referee score a variant on dev. Returns whether that was a new look.

        Twice: with the trade rules of the run, which is what would be
        traded, and as the referee's plain long-short book, which says how
        well the scores rank all stocks. Where the run's rules are that
        book, once. A variant scored before is read back from its files.
        The variant gets its results only when both are done and on file,
        so one that was interrupted in between has none.
        """
        assert variant.scores is not None
        folder = self.folder / variant.name
        key, files = self._score_files(variant)
        if self.is_scored(variant):
            on_file = _read_json(folder / "scored.json")
            variant.book, variant.rank = on_file.get("book"), on_file.get("rank")
            return False
        session = self.session
        for path in [folder / "scored.json", *files]:
            path.unlink(missing_ok=True)
        # Dev, and nothing else: this module never names another split.
        book = session.backend.evaluate(
            variant.scores,
            "dev",
            returns_path=files[0],
            start=session.dev_start(),
            rules=session.rules_for(self.target.record.trade_rules),
        )
        if self.same_book:
            rank = book
        else:
            rank = session.backend.evaluate(
                variant.scores,
                "dev",
                returns_path=files[1],
                start=session.dev_start(),
                rules=session.rules_for(self.rank_rules),
            )
        scratch = folder / "scored.json.tmp"
        scratch.write_text(
            json.dumps({"key": key, "book": book, "rank": rank}, default=str), encoding="utf-8"
        )
        scratch.replace(folder / "scored.json")
        variant.book, variant.rank = book, rank
        return True

    def returns(self, variant: Variant, which: str) -> pd.Series:
        """Daily dev returns of a scored variant: ``book`` after costs, ``rank`` before."""
        folder = self.folder / variant.name
        if which == "book":
            return read_daily_returns(folder / "book.parquet")["net"]
        name = "book.parquet" if self.same_book else "rank.parquet"
        return read_daily_returns(folder / name)["gross"]


# --- the numbers -----------------------------------------------------------------
def holm(p_values: list[float]) -> list[float]:
    """Holm's step-down correction: each p-value, allowing for all that were looked at."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    largest = 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = largest
    return adjusted


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _mean(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _period_values(metrics: dict[str, Any] | None, name: str) -> list[float | None]:
    listed = (metrics or {}).get("periods")
    if not isinstance(listed, list):
        return []
    return [_number(part.get(name)) if isinstance(part, dict) else None for part in listed]


@dataclass
class Measure:
    """How far one figure falls when a part is scrambled, and what that is worth."""

    with_it: float | None = None  # the control's figure
    without: float | None = None  # mean over the draws
    drop: float | None = None
    se: float | None = None
    tstat: float | None = None
    p_two_sided: float | None = None
    p_adjusted: float | None = None
    by_period: list[float | None] = field(default_factory=list)
    draws: list[float] = field(default_factory=list)  # the fall in each draw
    note: str = ""

    @property
    def clear(self) -> bool:
        return self.p_adjusted is not None and self.p_adjusted <= CLEAR_P_VALUE

    def as_dict(self) -> dict[str, Any]:
        return {
            "with": self.with_it,
            "without": self.without,
            "drop": self.drop,
            "se": self.se,
            "tstat": self.tstat,
            "p_two_sided": self.p_two_sided,
            "p_adjusted": self.p_adjusted,
            "by_period": self.by_period,
            "draws": self.draws,
            "note": self.note,
        }


@dataclass
class Row:
    """One line of the report: one part, over all its draws."""

    part: str
    label: str
    columns: tuple[str, ...]
    variants: list[Variant]
    traded: Measure = field(default_factory=Measure)  # Sharpe after costs, the run's rules
    ranking: Measure = field(default_factory=Measure)  # Sharpe before costs, long-short
    ic_with: float | None = None
    ic_without: float | None = None
    verdict: str = VERDICT_FAILED
    detail: str = ""

    @property
    def n_failed(self) -> int:
        """Draws that could not be trained or scored."""
        return sum(1 for variant in self.variants if variant.error)

    def as_dict(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "label": self.label,
            "columns": list(self.columns),
            "verdict": self.verdict,
            "detail": self.detail,
            "traded": self.traded.as_dict(),
            "ranking": self.ranking.as_dict(),
            "ic_with": self.ic_with,
            "ic_without": self.ic_without,
            "draws": [
                {
                    "name": v.name,
                    "draw": v.draw,
                    "error": v.error,
                    "unchanged": v.unchanged,
                    "seconds": round(v.seconds, 1),
                }
                for v in self.variants
            ],
        }


def measure(
    study: Study, control: Variant, variants: list[Variant], which: str, metric: str
) -> Measure:
    """The fall of one figure from the control to the mean of the scored draws."""
    result = control.book if which == "book" else control.rank
    found = Measure(with_it=_number((result or {}).get(metric)))
    scored = [v for v in variants if v.error is None and not v.unchanged]
    if not scored:
        return found
    results = [(v.book if which == "book" else v.rank) or {} for v in scored]
    found.without = _mean([_number(r.get(metric)) for r in results])
    if found.with_it is not None and found.without is not None:
        found.drop = found.with_it - found.without
    base = _period_values(result, metric)
    others = [_period_values(r, metric) for r in results]
    for i, value in enumerate(base):
        there = _mean([o[i] if i < len(o) else None for o in others])
        found.by_period.append(None if value is None or there is None else value - there)
    try:
        test = average_lead_test(
            study.returns(control, which), [study.returns(v, which) for v in scored]
        )
    except (ValueError, OSError, KeyError) as exc:
        # The same returns on both sides (scores that moved without moving a
        # position), too few days, or a file that is gone.
        found.note = str(exc)
        return found
    found.drop = float(test["lead"])
    found.se = float(test["se"])
    found.tstat = float(test["tstat"])
    found.p_two_sided = float(test["p_two_sided"])
    found.draws = [float(lead) for lead in test["leads"]]
    return found


def judge(rows: list[Row]) -> None:
    """Correct the tests for their number, and put each row's finding in a word."""
    tests = [m for row in rows for m in (row.traded, row.ranking) if m.p_two_sided is not None]
    for found, adjusted in zip(tests, holm([m.p_two_sided for m in tests]), strict=True):
        found.p_adjusted = adjusted
    for row in rows:
        scored = [v for v in row.variants if v.error is None]
        if not scored:
            row.verdict = VERDICT_FAILED
            row.detail = next((v.error or "" for v in row.variants if v.error), "")
            continue
        if all(v.unchanged for v in scored):
            row.verdict = VERDICT_UNUSED
            row.detail = "the scores did not change at all"
            continue
        clear = [m for m in (row.traded, row.ranking) if m.clear and m.drop is not None]
        signs = {m.drop > 0 for m in clear}
        if not clear:
            row.verdict = VERDICT_UNCLEAR
        elif signs == {True}:
            row.verdict = VERDICT_HELPS
        elif signs == {False}:
            row.verdict = VERDICT_HURTS
        else:
            row.verdict = VERDICT_MIXED
        failed = [v for v in row.variants if v.error]
        if failed:
            row.detail = (
                f"{len(failed)} of {len(row.variants)} draw(s) failed and are left out: "
                f"{failed[0].error}"
            )


# --- the whole thing ---------------------------------------------------------------
@dataclass
class Result:
    workdir: Path
    target: Target
    rows: list[Row]
    control: Variant
    reproduced: bool | None  # the control gave the logged scores back
    control_gap: float | None  # control Sharpe minus the logged one
    seed: int
    repeats: int
    counted_now: int  # variants scored for the first time by this command
    counted: int  # variants on record for this data in this workspace, these included
    trained: int
    seconds: float
    rules: str
    data: str
    dev: str
    periods: list[tuple[str, str]]
    metric: str
    # The search the run was chosen in (see ``chosen_among``): configurations
    # scored on dev here, earlier ones the search built on, and the Sharpe
    # the best of that many gets from luck alone.
    tries: int = 0
    earlier: int = 0
    luck: float | None = None
    report_path: Path | None = None
    interrupted: bool = False

    @property
    def failed(self) -> list[Row]:
        """Rows with a draw that could not be trained or scored."""
        return [row for row in self.rows if row.n_failed]

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "run_id": self.target.record.run_id,
            "what": self.target.describe(),
            "members": [m.run_id for m in self.target.members],
            "rules": self.rules,
            "data": self.data,
            "dev": self.dev,
            "periods": [list(p) for p in self.periods],
            "seed": self.seed,
            "repeats": self.repeats,
            "reproduced": self.reproduced,
            "control_gap": self.control_gap,
            "control": {"book": self.control.book, "rank": self.control.rank},
            "tries": self.tries,
            "earlier": self.earlier,
            "luck": self.luck,
            "counted_now": self.counted_now,
            "counted": self.counted,
            "trained": self.trained,
            "seconds": round(self.seconds, 1),
            "interrupted": self.interrupted,
            "rows": [row.as_dict() for row in self.rows],
        }


def chosen_among(session: Session) -> tuple[int, int, float | None]:
    """The search a run of this workspace was chosen in: tries here, earlier ones, luck.

    The tries are the configurations scored on dev in this workspace on this
    data. Earlier research on file in the library is counted in only when
    the search here built on it (a researcher that was shown it, or a rerun
    of one of its results), as the research report does. Last, the Sharpe
    ratio the best of that many gets from luck alone: the scale of how much
    of a chosen run's dev result is chance, and so of how far a fall measured
    on the same dev periods can be chance too.
    """
    runs = on_data(session.log.runs(), session.data_tag())
    tries = [r for r in ranked(runs, session.config.rank_by) if not r.baseline]
    days = [d for d in (r.metric("n_days") for r in tries) if d]
    n_days = int(max(days, default=0))
    search = earlier_search(session, n_days)
    earlier = search.earlier if search is not None and search.builds_on_it else 0
    error = typical_lead_error(session, tries, latest_baseline(runs))
    return len(tries), earlier, luck_allowance(len(tries) + earlier, n_days, error)


def _same_scores(left: pd.Series, right: pd.Series) -> bool:
    if not left.index.equals(right.index):
        return False
    a, b = left.to_numpy(dtype="float64"), right.to_numpy(dtype="float64")
    return bool(np.allclose(a, b, rtol=0.0, atol=SAME_SCORES, equal_nan=True))


def _estimate(target: Target, variants: int) -> str:
    """ "about 40 minutes", from how long the runs took when they were trained."""
    seconds = 0.0
    for member in target.members:
        took = _number(member.train.get("duration_s"))
        if took is None:
            return ""
        seconds += took
    total = seconds * variants
    if total < 90:
        return f", about {max(1, round(total))} seconds if nothing is on file"
    return f", about {max(1, round(total / 60))} minutes if nothing is on file"


def run_ablation(
    session: Session,
    run_id: str | None = None,
    *,
    only: list[str] | None = None,
    repeats: int = 1,
    seed: int = 0,
    say: Any = None,
) -> Result:
    """Take one run of ``session``'s workspace apart, and write the report. Blocking.

    ``only`` names the parts to scramble (default: every part the data has,
    and all of them at once). Raises AblationError when nothing can be done.
    """
    say = say or (lambda text: None)
    if repeats < 1:
        raise AblationError("--repeats must be at least 1")
    if seed < 0:
        raise AblationError("--seed must be 0 or more")
    cfg = session.config
    started = time.monotonic()
    target = resolve(session, run_id)
    available = parts_of(session)
    if not available:
        raise AblationError(
            f"the sessions of {cfg.workdir} gave their strategies prices only, so there is no "
            "group of inputs to take out. The groups come with --fundamentals, --events and "
            "--announcements."
        )
    wanted = list(only) if only else [*(part.key for part in available), ALL]
    unknown = [name for name in wanted if name != ALL and name not in {p.key for p in available}]
    if unknown:
        raise AblationError(
            f"this workspace's data has no {', '.join(unknown)}. It has: "
            f"{', '.join(part.key for part in available)}"
        )
    chosen = [part for part in available if part.key in wanted]
    with_all = ALL in wanted and len(available) > 1
    if ALL in wanted and len(available) == 1 and not chosen:
        chosen = list(available)  # one group: all of them is that one

    study = Study(session, target, seed, say)
    plan: list[tuple[str, str, list[Part]]] = [(part.key, part.label, [part]) for part in chosen]
    if with_all:
        plan.append((ALL, ALL_LABEL, list(available)))
    n_variants = 1 + len(plan) * repeats
    say(
        f"[ablation] {target.record.run_id}: {target.describe()}, traded as "
        f"{rules_text(cfg.book, target.record.trade_rules)}"
    )
    say(
        f"[ablation] up to {n_variants * len(target.members)} training runs on dev"
        f"{_estimate(target, n_variants)}"
    )

    panel = session.prices()
    rows: list[Row] = []
    counted_before = ablation_tries(session.log.events()).get(study.data_tag, 0)
    interrupted = False
    control = Variant(CONTROL, CONTROL, 0, [])
    reproduced: bool | None = None
    control_gap: float | None = None
    now: float | None = None
    # A scrambled copy of the data that a killed command left behind.
    for left in (study.folder / "data").glob("*.parquet"):
        with contextlib.suppress(OSError):
            left.unlink()

    on_record = {key for key in map(ablation_key, session.log.events()) if key is not None}

    def count(part: str, draw: str) -> None:
        """Put one look at dev on record, unless the log has it. Before the look is taken,
        so that none can go uncounted; by the log, whatever files are in the folder."""
        event = dict(
            run_id=target.record.run_id,
            fingerprint=target.record.fingerprint,
            data_tag=study.data_tag,
            part=part,
            draw=draw,
        )
        key = ablation_key({"kind": ABLATION_EVENT, **event})
        if key not in on_record:
            session.log.append(ABLATION_EVENT, **event)
            on_record.add(key)

    try:
        say("[ablation] control: the run as it was")
        study.make(control, panel)
        if control.error is not None:
            raise AblationError(
                f"the run could not be trained again as it was, so there is nothing to compare "
                f"with. {control.error}"
            )
        try:
            owner = target.record.based_on or target.record.run_id
            reproduced = _same_scores(control.scores, load_predictions(session, owner, "dev"))
        except (OSError, ValueError, KeyError):
            reproduced = None
        if reproduced is not True:
            # Scores that are not known to be the run's own are a configuration of their own.
            count(CONTROL, "control")
        try:
            study.score(control)
        except SCORING_ERRORS as exc:
            raise AblationError(
                f"the referee could not score the run trained again. {type(exc).__name__}: {exc}"
            ) from exc
        if (control.book or {}).get("valid") is False:
            raise AblationError(
                f"the referee flagged the run trained again: {(control.book or {}).get('flags')}"
            )
        logged = target.record.metric("sharpe")
        now = _number((control.book or {}).get("sharpe"))
        if logged is not None and now is not None:
            control_gap = now - logged
        say(
            f"[ablation]   dev sharpe {_fmt(now)}, "
            + ("the logged scores exactly" if reproduced else f"logged {_fmt(logged)}")
        )

        for key, label, parts in plan:
            columns = tuple(name for part in parts for name in part.columns)
            row = Row(key, label, columns, [])
            rows.append(row)
            for draw in range(repeats):
                variant = Variant(f"{key}_{seed}_{draw}", key, draw, parts)
                row.variants.append(variant)
                say(f"[ablation] without {label}" + (f", draw {draw + 1}" if repeats > 1 else ""))
                study.make(variant, panel)
                if variant.error is not None:
                    say(f"[ablation]   failed: {variant.error}")
                    continue
                if _same_scores(variant.scores, control.scores):
                    variant.unchanged = True
                    say("[ablation]   the scores did not change")
                    continue
                count(key, f"{seed}:{draw}")
                try:
                    study.score(variant)
                except SCORING_ERRORS as exc:
                    variant.error = f"the referee could not score it. {type(exc).__name__}: {exc}"
                    variant.error = variant.error[:600]
                    say(f"[ablation]   failed: {variant.error}")
                    continue
                say(
                    f"[ablation]   dev sharpe {_fmt(_number((variant.book or {}).get('sharpe')))}"
                    f" (control {_fmt(now)})"
                )
    except KeyboardInterrupt:
        interrupted = True
        say("\n[ablation] interrupted: what was finished is kept and is not trained again")
        if control.book is None:
            raise
    counted = ablation_tries(session.log.events()).get(study.data_tag, 0)

    for row in rows:
        for variant in row.variants:
            if variant.error is not None or variant.unchanged:
                continue
            if variant.book is None:
                variant.error = "interrupted before it was scored"
            elif variant.book.get("valid") is False:
                variant.error = f"flagged by the referee: {variant.book.get('flags')}"
        usable = [v for v in row.variants if v.error is None and not v.unchanged]
        row.traded = measure(study, control, usable, "book", "sharpe")
        row.ranking = measure(study, control, usable, "rank", "sharpe_gross")
        row.ic_with = _number((control.book or {}).get("ic"))
        row.ic_without = _mean([_number((v.book or {}).get("ic")) for v in usable])
    judge(rows)

    periods = [(p.start, p.end) for p in session.dev_periods()]
    try:
        tries, earlier, luck = chosen_among(session)
    except Exception:  # the looks are taken and counted: never lose the report to a yardstick
        tries, earlier, luck = 0, 0, None
    result = Result(
        workdir=cfg.workdir,
        target=target,
        rows=rows,
        control=control,
        reproduced=reproduced,
        control_gap=control_gap,
        seed=seed,
        repeats=repeats,
        counted_now=counted - counted_before,
        counted=counted,
        trained=control.trained + sum(v.trained for row in rows for v in row.variants),
        seconds=time.monotonic() - started,
        rules=rules_text(cfg.book, target.record.trade_rules),
        data=session.backend.name,
        dev=f"{session.dev_start()} to {session.splits.dev_end}",
        periods=periods,
        metric=cfg.rank_by,
        tries=tries,
        earlier=earlier,
        luck=luck,
        interrupted=interrupted,
    )
    study.folder.mkdir(parents=True, exist_ok=True)
    (study.folder / RESULT_FILE).write_text(
        json.dumps(result.as_dict(), indent=2, default=str), encoding="utf-8"
    )
    result.report_path = cfg.workdir / f"ablation_{target.record.run_id}.md"
    result.report_path.write_text(render(result), encoding="utf-8")
    return result


# --- the report ------------------------------------------------------------------
def _fmt(value: float | None, pattern: str = "{:.2f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def _signed(value: float | None, pattern: str = "{:+.2f}") -> str:
    return _fmt(value, pattern)


def _p(value: float | None) -> str:
    if value is None:
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}" if value < 0.1 else f"{value:.2f}"


def _periods_cell(measure_: Measure) -> str:
    if not measure_.by_period:
        return "n/a"
    return " / ".join(_signed(value) for value in measure_.by_period)


def _table(header: list[str], lines: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(line) + " |" for line in lines]


VERDICT_WORDS = {
    VERDICT_HELPS: "**helps**: the result falls without it, by more than noise",
    VERDICT_HURTS: "**hurts**: the result is better without it, by more than noise",
    VERDICT_MIXED: "**mixed**: one measure falls and the other rises, both by more than noise",
    VERDICT_UNCLEAR: "**no clear effect**: the change is within noise",
    VERDICT_UNUSED: "**not used**: scrambling it changed no score",
    VERDICT_FAILED: "**could not be measured**",
}


def _columns_text(columns: tuple[str, ...], limit: int = 6) -> str:
    shown = ", ".join(f"`{name}`" for name in columns[:limit])
    return shown + (f" and {len(columns) - limit} more" if len(columns) > limit else "")


def _clear_at(n_open: int) -> float:
    """How many times its noise a fall has to be when ``n_open`` tests are still to be decided.

    Holm's correction takes the tests from the smallest p-value up: the first
    is held to 0.05 over the number of tests, each next one to 0.05 over the
    number not yet found clear.
    """
    return NormalDist().inv_cdf(1 - CLEAR_P_VALUE / 2 / max(1, n_open))


def _finding(row: Row, n_tests: int = 1, n_clear: int = 0, luck: float | None = None) -> str:
    """One sentence on a row, for the list above the tables.

    ``n_tests`` tests are in the report and ``n_clear`` of them are clear.
    ``luck`` is what having been picked on dev is worth by chance, when the
    report's first lines give it.
    """
    text = f"- **{row.label}** ({len(row.columns)} columns): {VERDICT_WORDS[row.verdict]}."
    if row.verdict == VERDICT_UNUSED:
        return (
            f"{text} What these columns say about single companies makes no difference to "
            "this model as it stands (see *Not used* below for what that does not rule out)."
        )
    if row.verdict == VERDICT_FAILED:
        return f"{text} {row.detail}".rstrip()
    traded, ranking = row.traded, row.ranking
    bits = []
    if traded.drop is not None:
        noise = f" (noise {_fmt(traded.se)})" if traded.se is not None else ""
        bits.append(f"what you would trade falls by {_signed(traded.drop)} Sharpe{noise}")
    if ranking.drop is not None:
        noise = f" (noise {_fmt(ranking.se)})" if ranking.se is not None else ""
        bits.append(f"the ranking of all stocks by {_signed(ranking.drop)}{noise}")
    if bits:
        sentence = ", and ".join(bits)
        text += f" Without it, {sentence}."
    if row.verdict == VERDICT_UNCLEAR:
        need = _clear_at(n_tests - n_clear)
        seen = [
            f"{need * m.se:.2f} Sharpe in {what}"
            for m, what in ((traded, "what you would trade"), (ranking, "the ranking"))
            if m.se is not None
        ]
        if seen:
            found = f", {n_clear} of them clear" if n_clear else ""
            text += (
                f" Allowing for the {n_tests} tests in this report{found}, a fall has to be "
                f"about {need:.1f} times its noise to stand out: {' and '.join(seen)}. A "
                "smaller one could not have been told from zero here, so this is not proof "
                "that it adds nothing."
            )
    if row.verdict == VERDICT_HELPS and luck and traded.drop is not None and traded.drop < luck:
        text += (
            f" In what you would trade the fall is smaller than the {luck:.2f} Sharpe that "
            "having been picked on dev is worth by chance alone (see the first lines), so "
            "by itself this does not show the input would help outside dev."
        )
    if row.detail:
        text += f" ({row.detail})"
    return text


def render(result: Result) -> str:
    """The report, in Markdown."""
    target = result.target
    record = target.record
    control = result.control
    n_periods = len(result.periods)
    lines = [
        f"# Which input data helps: {record.run_id}",
        "",
        f"- Run: {record.run_id}, {target.describe()}. Traded as {result.rules}.",
        f"- Data: {result.data}. Dev {result.dev}, in {n_periods} period(s); the model is "
        "fitted again before each period, on what came before it.",
        "- Everything here is measured on **dev** (what you would call the validation folds). "
        "Validation and the sealed test period were not touched.",
    ]
    among = result.tries + result.earlier
    if among > 1:
        scale = (
            f" As a scale: the best of {among} configurations with no real edge lands "
            f"about {result.luck:.2f} Sharpe above the typical one."
            if result.luck
            else ""
        )
        built_on = (
            f", in a search that built on {result.earlier} more from earlier research"
            if result.earlier
            else ""
        )
        lines.append(
            f"- The run was chosen with its dev result in view, out of {result.tries} "
            f"configurations scored on these same dev periods{built_on}. In your terms: the "
            "model was selected on these folds, and here its inputs are judged on the same "
            "folds. Part of what a selected model gains from any input is chance that "
            "happened to pay on dev, and scrambling the input takes that away too. So the "
            f'falls below lean towards "helps", and a small one may not hold outside dev.{scale}'
        )
    if result.interrupted:
        lines.append(
            "- **This report is unfinished**: the command was interrupted. Run it again and "
            "it carries on from what is on file."
        )
    lines += ["", "## What was done", ""]
    lines += [
        "The run was trained again from scratch, once as it was (the control) and once for "
        "each group of inputs with that group scrambled: every company is handed the values "
        "another company had on the same day. The columns still look the same to the code, "
        "but they no longer say anything about the company they sit on. So each line below "
        "answers: what would this model have been worth if it had never had this input?",
        "",
    ]
    if result.reproduced:
        lines.append(
            "The control gave back the scores in the log exactly, so the retraining is "
            "repeatable and the differences below come from the scrambled inputs alone."
        )
    elif result.reproduced is False and target.is_blend and not target.exact_weights:
        lines.append(
            "The control did **not** give back the logged scores exactly (its dev Sharpe is "
            f"{_fmt(_number((control.book or {}).get('sharpe')))}, "
            f"{_signed(result.control_gap)} against the log). The weights of this blend are on "
            "record to four decimals only (it was made by an earlier version of this program), "
            "which is the likely cause. Every fall below is measured against the control, "
            "which was combined with the same weights as the variants."
        )
    elif result.reproduced is False:
        lines.append(
            "The control did **not** give back the logged scores exactly (its dev Sharpe is "
            f"{_fmt(_number((control.book or {}).get('sharpe')))}, "
            f"{_signed(result.control_gap)} against the log). Training this model is not "
            "exactly repeatable on this machine (threads, library versions or a random "
            "start), and that gap is a rough measure of how much. Every fall below is "
            "measured against the control, and a fall of about that size is not a finding."
        )
    else:
        lines.append(
            "Whether the control gave back the logged scores could not be checked (the run's "
            "stored scores could not be read). Every fall below is measured against the control."
        )
    for note in target.notes:
        lines.append("")
        lines.append(note)

    lines += ["", "## Findings", ""]
    tests = [
        m for row in result.rows for m in (row.traded, row.ranking) if m.p_two_sided is not None
    ]
    n_tests, n_clear = len(tests), sum(1 for m in tests if m.clear)
    luck = result.luck if among > 1 else None
    lines += [_finding(row, n_tests, n_clear, luck) for row in result.rows]

    lines += ["", "## What you would trade", ""]
    lines.append(
        f"Sharpe ratio after costs of the book the run is traded as ({result.rules}). "
        f"With every input: **{_fmt(_number((control.book or {}).get('sharpe')))}**."
    )
    lines.append("")
    header = [
        "Without",
        "Sharpe",
        "Fall",
        "Noise",
        "p",
        "p, all tests",
        f"Fall in each of the {n_periods} periods",
    ]
    table = []
    for row in result.rows:
        m = row.traded
        if row.verdict in (VERDICT_UNUSED, VERDICT_FAILED):
            table.append([row.label, "n/a", "n/a", "n/a", "n/a", "n/a", row.verdict])
            continue
        table.append(
            [
                row.label,
                _fmt(m.without),
                _signed(m.drop),
                _fmt(m.se),
                _p(m.p_two_sided),
                _p(m.p_adjusted),
                _periods_cell(m),
            ]
        )
    lines += _table(header, table)

    lines += ["", "## How well the scores rank all stocks", ""]
    lines.append(
        "The same scores as a plain long-short book over every stock (long the upper half "
        "of the ranking, short the lower), before costs, and the rank IC. This uses the "
        "whole ranking and not only the stocks that are bought, so it sees a change in the "
        "scores more sharply than the table above. With every input: Sharpe "
        f"**{_fmt(_number((control.rank or {}).get('sharpe_gross')))}**, IC "
        f"**{_fmt(_number((control.book or {}).get('ic')), '{:.4f}')}**."
    )
    lines.append("")
    header = [
        "Without",
        "Sharpe",
        "Fall",
        "Noise",
        "p",
        "p, all tests",
        "IC",
        f"Fall in each of the {n_periods} periods",
    ]
    table = []
    for row in result.rows:
        m = row.ranking
        if row.verdict in (VERDICT_UNUSED, VERDICT_FAILED):
            table.append([row.label, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", row.verdict])
            continue
        table.append(
            [
                row.label,
                _fmt(m.without),
                _signed(m.drop),
                _fmt(m.se),
                _p(m.p_two_sided),
                _p(m.p_adjusted),
                _fmt(row.ic_without, "{:.4f}"),
                _periods_cell(m),
            ]
        )
    lines += _table(header, table)

    if result.repeats > 1:
        lines += ["", "## Draw by draw", ""]
        lines.append(
            f"Each group was scrambled {result.repeats} times, each time with other companies' "
            "values, and the model trained again each time. The falls above are averages; "
            "these are the falls of the single draws, which shows how much the draw itself "
            "moves the answer. Every draw is compared with the same one control, so draws "
            "that agree are not independent confirmations of each other."
        )
        lines.append("")
        for row in result.rows:
            if row.traded.draws:
                lines.append(
                    f"- {row.label}: traded "
                    + ", ".join(_signed(v) for v in row.traded.draws)
                    + "; ranking "
                    + (", ".join(_signed(v) for v in row.ranking.draws) or "n/a")
                )

    lines += ["", "## How to read this", ""]
    lines += [
        "- **Fall**: the control's figure minus the figure without the group. Positive: the "
        "input was helping. Negative: the model does better without it.",
        "- **Noise**: the standard error of the fall, from the two series of daily returns "
        "compared day by day. The two models trade nearly the same book on the same days, so "
        "this is far smaller than the uncertainty of either Sharpe ratio on its own. It is "
        "the noise of the days in dev. It does not contain the chance in which run was "
        "picked (the first lines).",
        "- **p**: how often a gap this large, in either direction, would turn up if the group "
        "made no difference. **p, all tests** is the same after allowing for every test in "
        f"both tables of this report ({n_tests} here; Holm's correction). A finding is called "
        f"clear at {CLEAR_P_VALUE:g} or below there. With {n_tests} tests that takes a fall "
        f"of up to about {_clear_at(n_tests):.1f} times its noise: the bar is highest for the "
        "first finding and comes down a little for each test already found clear. A report "
        "asked for with fewer groups (`--only`) corrects for fewer tests, so read a finding "
        "from a narrower report with that in mind.",
        "- **Fall in each period**: the same fall, fold by fold, oldest first. An input that "
        "helps in one period and hurts in the next is not one to count on.",
        "- **Not used**: scrambling the group changed no score (to nine decimals), so it was "
        "not scored. What the group says about single companies makes no difference to this "
        "model. Usually the code does not read those columns. It is also what you see when "
        "the code reads them only as whole-market figures of a day (an average over all "
        "companies, which the scramble keeps), or when a model that picks its inputs passed "
        "them over because better ones were there."
        + (
            " The last line of the tables, with every group scrambled at once, is trained in "
            "full for that reason."
            if any(row.part == ALL for row in result.rows)
            else " A report with every group, which this one is not, has a last line with "
            "all of them scrambled at once for that reason."
        ),
    ]

    lines += ["", "## What this cannot tell", ""]
    lines += [
        '- "No clear effect" is not "useless". It means the fall is too small to tell from '
        "noise on this much history.",
        "- Groups can stand in for each other. If two carry the same information, each can "
        "be taken out alone without loss. The line with all of them at once shows what the "
        "extra data is worth together.",
        "- More draws (`--repeats`) sharpen the estimate of one fall. Neither they nor "
        "another `--seed` make it surer that the fall would hold outside dev: every draw is "
        "measured against the one control, on the same dev periods.",
        "- It is about this one model. A model built for a group might use it better.",
        "- The scrambled columns are still there as noise the model has to learn to ignore, "
        "so a fall is, if anything, a little overstated.",
        "- Taking a group out because of this table is a choice made on dev, like any other "
        "tuning. It is not a result until validation agrees.",
    ]
    if "announcements" in {row.part for row in result.rows}:
        lines.append(
            "- The announcement scores come from a language model that may know how these "
            "years turned out. A fall without them can be that hindsight, not skill "
            "(see the note on them in the research report)."
        )

    lines += ["", "## Counted", ""]
    made = sum(
        1 for row in result.rows for v in row.variants if v.error is None and not v.unchanged
    )
    again = (
        ""
        if result.reproduced is True
        else " The control did not give back the run's own scores, so it is counted as one more."
        if result.reproduced is False
        else " The control could not be checked against the run's own scores, so it is "
        "counted as one more."
    )
    lines.append(
        f"{made} variant(s) were scored on dev for this table; {result.counted_now} look(s) "
        f"at dev were put on record by this command.{again} A look is put on record before "
        "the referee is asked, so the two numbers differ when a variant was counted by an "
        "earlier command, or was counted and then could not be scored. This workspace has "
        f"{result.counted} on record for this data. None of them can "
        "be picked, blended or shortlisted, and the researcher is never shown them. They are "
        "still looks at dev: if you choose the inputs of the next search from this table, "
        "they count as tries, and the research report and the library add them in."
    )
    lines += [
        "",
        f"Seed {result.seed}, {result.repeats} draw(s) per group, {result.trained} training "
        f"run(s) now, {result.seconds / 60:.1f} minutes. The same seed gives the same "
        "scramble; what is on file is not trained again. Each command for this run writes "
        "this file anew: the full command brings the full report back without training.",
        "",
    ]
    return "\n".join(lines)


# --- the command line --------------------------------------------------------------
def recorded_data(log: ResearchLog, run_id: str | None) -> dict[str, Any]:
    """The data settings of the session that made ``run_id``, else of the last session."""
    starts = [
        event
        for event in log.events()
        if event["kind"] == "session" and event.get("event") == "start"
    ]
    record = log.runs().get(run_id or "")
    if record is not None and record.session:
        for event in starts:
            if event.get("session") == record.session and isinstance(event.get("data"), dict):
                return event["data"]
    for event in reversed(starts):
        if isinstance(event.get("data"), dict):
            return event["data"]
    return {}


def config_for(
    workdir: Path,
    run_id: str | None = None,
    *,
    settings: Path | None = None,
    train_timeout: int | None = None,
    memory_dir: Path | None = None,
    quiet: bool = False,
) -> AgentConfig:
    """The configuration of a command that takes a run of ``workdir`` apart.

    The data settings are the ones the run's own session recorded, so that
    the panel is the one the run was made on. The settings file gives the
    time limit of a training run, how runs are ranked, and where the library is.
    """
    from . import config as config_module
    from .run import recorded_book

    there = AgentConfig(goal="(ablation)", workdir=workdir)
    if not there.log_path.is_file():
        raise AblationError(
            f"{there.workdir} is not a workspace with a research log (no {there.log_path.name} "
            f"in {there.state_dir}). Give the --workdir of the session that made the run."
        )
    log = ResearchLog(there.log_path)
    file = find_settings(settings)
    found = load_settings(file) if file is not None else {}
    values: dict[str, Any] = {
        key: found[key] for key in ("train_timeout_s", "rank_by", "memory_dir") if key in found
    }
    if train_timeout is not None:
        values["train_timeout_s"] = train_timeout
    values["memory_dir"] = (
        memory_dir or values.get("memory_dir") or config_module.DEFAULT_MEMORY_DIR
    )
    data = recorded_data(log, run_id)
    for key in ("universe", "start"):
        if isinstance(data.get(key), str):
            values[key] = data[key]
    if isinstance(data.get("tickers"), list) and data["tickers"]:
        values["tickers"] = [str(ticker) for ticker in data["tickers"]]
    for key in COLUMN_GROUPS:
        values[key] = data.get(key) is True
    book = recorded_book(log, run_id)
    if book is not None:
        values["book"] = book
    config = AgentConfig(
        goal="(ablation)", workdir=workdir, demo=data.get("demo") is True, quiet=quiet, **values
    )
    # As for a session: strategy code is kept from reading the file with the key.
    config.protected_dirs.extend(path for path in (env_file(),) if path is not None)
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.ablation",
        description="Show which input data a run really uses: train it again with one group "
        "of inputs scrambled at a time and see how far its dev result falls, and whether "
        "that is more than noise. Uses dev only; validation and test are never touched. "
        "No language model is called.",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        required=True,
        help="The workspace of the session that made the run.",
    )
    parser.add_argument(
        "--run",
        help="The run to take apart (default: the first contender for the shortlist, or the "
        "best on dev when no run beat the baseline).",
    )
    parser.add_argument(
        "--only",
        help="Comma-separated groups to take out (default: every group the data has, and "
        f"all at once). Names: {', '.join(part_choices())}.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many times each group is scrambled, each with other companies' values "
        "(default 1). More draws cost as many training runs and take out the luck of one draw.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Which scramble (default 0). The same seed repeats it."
    )
    parser.add_argument(
        "--train-timeout",
        type=int,
        help="Seconds one training run may take (default: as in the settings file, else 1800).",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="Settings file to take train_timeout_s, rank_by and memory_dir from (default: "
        "settings.toml here, if there is one).",
    )
    parser.add_argument("--memory-dir", type=Path, help="The library folder, if not the default.")
    parser.add_argument("--quiet", action="store_true", help="Print only the result.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # A console that cannot show a character (a Windows code page, when the
    # output is piped or written to a file) must print "?" and carry on.
    from data.edgar import plain_output

    plain_output()
    only = [name.strip() for name in (args.only or "").split(",") if name.strip()] or None
    unknown = sorted(set(only or ()) - set(part_choices()))
    if unknown:
        print(f"error: unknown --only {unknown}; choose from {part_choices()}", file=sys.stderr)
        return 2

    def say(text: str) -> None:
        if not args.quiet:
            print(text, flush=True)

    try:
        config = config_for(
            args.workdir,
            args.run,
            settings=args.settings,
            train_timeout=args.train_timeout,
            memory_dir=args.memory_dir,
            quiet=args.quiet,
        )
        from .keepgoing import search_is_running

        if search_is_running(config):
            raise AblationError(
                f"a search is running in {config.workdir} (--keep-going). Stop or pause it "
                "first (`python -m agent.run --stop` or `--pause`, with the same --workdir): "
                "this command trains on the same machine and writes in the same workspace."
            )
        session = Session.create(config)
        session.prices()
        # The library says whether the search here built on earlier research.
        try:
            attach(session)
        except Exception as exc:
            say(
                f"note: the library could not be read ({type(exc).__name__}: {exc}), so the "
                "report counts this workspace's tries only"
            )
        result = run_ablation(
            session, args.run, only=only, repeats=args.repeats, seed=args.seed, say=say
        )
    except FileNotFoundError as exc:
        print(
            f"error: {exc}\nThe ablation needs the price cache the run was made on.",
            file=sys.stderr,
        )
        return 2
    except (AblationError, BackendError, SettingsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: the ablation could not be run. {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted before the control was done; nothing to report", file=sys.stderr)
        return 2
    # Put the count where later workspaces will find it.
    filed = ""
    try:
        file_workspace(session.config, session)
        filed = f"counted in the library at {session.config.memory_dir}"
    except Exception as exc:
        print(
            f"note: this workspace could not be filed in the library ({exc}), so later "
            f"workspaces will not count these variants. `python -m agent.library add "
            f"{session.config.workdir}` files it."
        )
    print()
    for row in result.rows:
        print(f"{row.label}: {row.verdict}" + (f" ({row.detail})" if row.detail else ""))
    print(f"report: {result.report_path}")
    if filed:
        say(f"{result.counted_now} new look(s) at dev, {filed}")
    return 1 if result.failed or result.interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
