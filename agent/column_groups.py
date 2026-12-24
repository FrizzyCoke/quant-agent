"""The groups of columns a session can add to the price panel.

The cache may hold more than prices: tables with one row per price row, each
with what was known of a company on that day (company financials, company
events). A session reads one of them only when it asks, with a switch of the
group's name. This module is the list of those groups and of what the agent
needs to know of each. Everything else loops over it: the settings, the
flags, the backend, the description of the data, the report and the library.

To add a group: a ``GroupSpec`` here, a bool of the same name in
``AgentConfig`` (and the name in ``agent.config.COLUMN_GROUPS``), its text for
the researcher in ``agent.prompts.GROUP_RULES`` and for the auditor in
``agent.auditor.GROUP_NOTES`` and ``GROUP_CHECKS``, and demo data in
``agent.demo_data``. By hand, because they are prose or another language: the
entry in ``settings.toml``, the two messages in ``agent/run.py`` that list
the flags, the flag of the dataset in ``agent/dashboard.py`` and its line in
``dashboard_page.html``, and the READMEs.

``COLUMNS`` of a group's module may name more columns than a cache has (a
group whose columns depend on what was built). A session describes only the
ones its panel holds (``Session.column_groups``).
"""

from __future__ import annotations

from dataclasses import dataclass

from data.announcements import HINDSIGHT_NOTE

from .config import COLUMN_GROUPS


@dataclass(frozen=True)
class GroupSpec:
    """What the agent knows of one group of columns before any data is read."""

    # The name of its switch: the AgentConfig field, the entry under [data] in
    # the settings file, the --flag, and the key in a dataset's description.
    key: str
    # What it is called in messages: "company financials".
    label: str
    # What a few of its columns are, for the help of the flag.
    examples: str
    # The module of the data layer with its ``COLUMNS`` (name to meaning) and
    # ``RULE`` (one sentence on when a record reaches a row).
    module: str
    # In ``data.store``: says whether the cache has the table. In
    # ``data.loader``: reads it, with the arguments of ``load_prices``.
    has: str
    load: str
    # The command that adds the table to the cache.
    build: str
    # What the table is made from, after "They are built from".
    built_from: str
    # The whole command that builds the table again for the prices now in the
    # cache, from what was downloaded before. Messages print it as it is, so
    # it must run as written.
    rebuild: str
    # Where the table of the demo comes from.
    demo_source: str
    # Where the table comes from when meta.json does not say.
    default_source: str
    # A sentence for the description of the data, after the rule and the source.
    note: str = ""
    # A standing doubt about the whole group, for whoever reads a result made
    # with it: shown with the description of the data and in the report.
    caution: str = ""


SPECS: dict[str, GroupSpec] = {
    spec.key: spec
    for spec in (
        GroupSpec(
            key="fundamentals",
            label="company financials",
            examples="sales, profit, debt, market value, as known on each day",
            module="data.fundamentals",
            has="has_fundamentals",
            load="load_fundamentals",
            build="python -m data.sharadar --add-fundamentals",
            built_from="Sharadar's fundamentals table",
            rebuild="python -m data.sharadar --add-fundamentals --skip-download",
            demo_source="simulated company reports (not real companies)",
            default_source="company reports in the price cache",
            note="Money is in US dollars.",
        ),
        GroupSpec(
            key="events",
            label="company events",
            examples=(
                "days since results and other reported events, the price reaction to results, "
                "insider buying and selling, as known on each day, and sector and industry"
            ),
            module="data.events",
            has="has_events",
            load="load_events",
            build="python -m data.sharadar --add-events",
            built_from="Sharadar's events and insiders tables",
            rebuild="python -m data.sharadar --add-events --skip-download",
            demo_source="simulated filings and insider trades (not real companies)",
            default_source="company filings in the price cache",
        ),
        GroupSpec(
            key="announcements",
            label="announcement scores",
            examples=(
                "the tone, surprise, outlook, hype and risk a language model read in each "
                "company's latest results press release, as known on each day"
            ),
            module="data.announcements",
            has="has_announcements",
            load="load_announcements",
            build="python -m data.edgar --build",
            built_from=(
                "press releases downloaded from the SEC (python -m data.edgar) and scored by a "
                "language model (python -m agent.text_scoring)"
            ),
            # It has no --skip-download: it never downloads, and says what is missing.
            rebuild="python -m data.edgar --build",
            demo_source="simulated scores (no text was read and no model was asked)",
            default_source="company press releases scored by a language model",
            caution=HINDSIGHT_NOTE + ".",
        ),
    )
}

if tuple(SPECS) != COLUMN_GROUPS:  # pragma: no cover - a programming error
    raise RuntimeError("agent.config.COLUMN_GROUPS and agent.column_groups.SPECS must agree")


def labels(keys) -> str:
    """The groups named in ``keys``, as words: "company financials and company events"."""
    names = [SPECS[key].label for key in COLUMN_GROUPS if key in set(keys)]
    return " and ".join(names)
