"""The rules for announcement scores: preparing a text, reading an answer, the daily table.

No network and no model: the texts and the scores are made up.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data import announcements as A

ZERO = dict.fromkeys(A.FIELDS, 0)


# --- kinds ---------------------------------------------------------------------------------
def test_an_8k_with_item_2_02_is_a_results_announcement():
    assert A.kind_of("2.02,9.01") == A.EARNINGS
    assert A.kind_of("9.01, 2.02") == A.EARNINGS
    assert A.kind_of("5.02,9.01") == A.OTHER
    assert A.kind_of("12.02") == A.OTHER  # not "2.02" inside another number
    assert A.kind_of("") == A.OTHER
    assert A.kind_of(None) == A.OTHER


# --- the answer ----------------------------------------------------------------------------
def answer(**changes) -> str:
    return json.dumps({"usable": True, **ZERO, **changes})


def test_a_well_formed_answer_is_read():
    found = A.parse_scores(answer(tone=2, surprise=-1, outlook=1, hype=1, risk=2))
    assert found == {"usable": True, "tone": 2, "surprise": -1, "outlook": 1, "hype": 1, "risk": 2}


def test_words_around_the_json_do_not_matter():
    reply = f"Here is my reading.\n```json\n{answer(tone=-2)}\n```\nThat is all."
    assert A.parse_scores(reply)["tone"] == -2


def test_whole_numbers_written_as_decimals_are_accepted_and_fractions_are_not():
    assert A.parse_scores(answer(tone=1.0))["tone"] == 1
    assert A.parse_scores(answer(tone=0.5)) is None


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I cannot tell.",
        "{not json}",
        answer(tone=3),  # above the range
        answer(hype=-1),  # below the range
        answer(risk="high"),
        answer(tone=True),
        answer(tone=None),
        '{"usable": true, "tone": NaN, "surprise": 0, "outlook": 0, "hype": 0, "risk": 0}',
        '{"usable": true, "tone": 1e400, "surprise": 0, "outlook": 0, "hype": 0, "risk": 0}',
        json.dumps({"usable": True, "tone": 1}),  # fields missing
        json.dumps({**ZERO, "usable": "yes"}),
        json.dumps([1, 2, 3]),
    ],
)
def test_anything_else_is_refused_not_repaired(reply):
    assert A.parse_scores(reply) is None


def test_usable_defaults_to_true_and_false_is_kept():
    assert A.parse_scores(json.dumps(ZERO))["usable"] is True
    assert A.parse_scores(json.dumps({**ZERO, "usable": False}))["usable"] is False


def test_the_first_answer_that_fits_is_taken():
    reply = f'{{"note": "thinking"}} {answer(tone=1)} {answer(tone=-1)}'
    assert A.parse_scores(reply)["tone"] == 1


def test_the_instruction_names_every_field_and_every_placeholder():
    for name, (low, high, _) in A.FIELDS.items():
        assert f"{name} ({low} to {high})" in A.PROMPT
    for placeholder in (A.COMPANY, A.SYMBOL, A.LINK, "year T"):
        assert placeholder in A.PROMPT
    example = A.PROMPT.splitlines()[-1]
    assert A.parse_scores(example) == {"usable": True, **ZERO}


def test_the_message_wraps_the_text_and_says_which_kind():
    message = A.message_for(A.EARNINGS, "Sales rose.")
    assert "<announcement>\nSales rose.\n</announcement>" in message
    assert A.KIND_LABELS[A.EARNINGS] in message
    assert A.KIND_LABELS[A.OTHER] in A.message_for("something new", "x")


# --- preparing a text ----------------------------------------------------------------------
def prepare(text, names=("ACME HOLDINGS INC",), tickers=("ACME",), year=2017, **more):
    return A.prepare_text(text, names=list(names), tickers=list(tickers), year=year, **more)


def test_the_company_name_is_hidden_in_every_form():
    text = (
        "ACME HOLDINGS, INC. REPORTS RECORD QUARTER\n"
        "Acme Holdings Inc. today said sales rose. Acme Holdings expects more. "
        "Customers love Acme. The outlook for Acme's products is good."
    )
    out = prepare(text)
    assert "acme" not in out.lower()
    assert out.count(A.COMPANY) == 5
    assert "said sales rose." in out  # the sentence keeps its own full stop


def test_a_full_stop_that_ends_a_sentence_is_not_taken_with_the_name():
    out = prepare("Sales rose at Acme Holdings. Profit fell at Acme.")
    assert out == f"Sales rose at {A.COMPANY}. Profit fell at {A.COMPANY}."


def test_former_names_and_state_suffixes_are_hidden_too():
    out = prepare(
        "Widget Works Corp, formerly Old Widget Co., grew.",
        names=["WIDGET WORKS CORP /DE/", "OLD WIDGET CO"],
        tickers=["WW"],
    )
    assert "widget" not in out.lower()


def test_a_name_that_is_an_everyday_word_is_left_alone_in_lower_case():
    out = prepare(
        "Target reported sales. Our target for margins is unchanged.",
        names=["TARGET CORP"],
        tickers=["TGT"],
    )
    assert out == f"{A.COMPANY} reported sales. Our target for margins is unchanged."


ORDINARY_WORDS = [
    # (names, tickers, text, what must still be there, how often the name is hidden)
    (
        ["FIFTH THIRD BANCORP"],
        ["FITB"],
        "Fifth Third Bancorp reported third quarter net income. Third quarter results "
        "rose, said Fifth Third.",
        ["third quarter net income", "Third quarter results"],
        2,
    ),
    (
        ["FIVE BELOW, INC"],
        ["FIVE"],
        "Results were below expectations in the five weeks. Five Below opened stores.",
        ["below expectations", "five weeks"],
        1,
    ),
    (
        ["Six Flags Entertainment Corp"],
        ["SIX"],
        "For the six months ended June 30, Six Flags grew.",
        ["six months"],
        1,
    ),
    (
        ["RANGE RESOURCES CORP"],
        ["RRC"],
        "Above the high end of the guidance range. Range expects growth, said Range's CEO.",
        ["guidance range"],
        2,
    ),
    (["BASIC ENERGY SERVICES INC"], ["BAS"], "Basic and diluted loss per share", ["Basic"], 0),
    (
        ["PROGRESS SOFTWARE CORP /MA"],
        ["PRGS"],
        "We made good progress on costs. Progress Software grew.",
        ["good progress on costs"],
        1,
    ),
    (
        ["BED BATH & BEYOND INC"],
        ["BBBY"],
        "Factors beyond our control. Bed Bath & Beyond Inc. said.",
        ["beyond our control"],
        1,
    ),
    (
        ["FIRST SOLAR, INC."],
        ["FSLR"],
        "Net sales of solar modules rose. First Solar said.",
        ["solar modules"],
        1,
    ),
    (
        ["UNITED STATES STEEL CORP"],
        ["X"],
        "Shipments in the United States rose. United States Steel Corporation said.",
        ["the United States rose"],
        1,
    ),
    (
        ["INTERNATIONAL BUSINESS MACHINES CORP"],
        ["IBM"],
        "Its international business grew 5%. IBM said.",
        ["international business grew"],
        1,
    ),
    (
        ["BANK OF NEW YORK MELLON CORP"],
        ["BK"],
        "The Bank of England raised rates in New York. The Bank of New York Mellon said.",
        ["Bank of England", "in New York"],
        1,
    ),
    (
        ["DOLLAR GENERAL CORP"],
        ["DG"],
        "Each dollar spent. Dollar General opened 900 stores. A general increase.",
        ["Each dollar spent", "A general increase"],
        1,
    ),
    (
        ["WHOLE FOODS MARKET INC"],
        ["WFM"],
        "For the whole year. Whole Foods Market said. Whole Foods grew.",
        ["the whole year"],
        2,
    ),
    (
        ["TRACTOR SUPPLY CO"],
        ["TSCO"],
        "Our supply chain. Tractor Supply Company said.",
        ["supply chain"],
        1,
    ),
    (
        ["WASTE MANAGEMENT INC"],
        ["WM"],
        "Our waste management services grew. Waste Management said.",
        ["waste management services"],
        1,
    ),
    (
        ["CHENIERE ENERGY INC"],
        ["LNG"],
        "We exported 60 LNG cargoes. LNG shares rose. Cheniere said.",
        ["60 LNG cargoes"],
        2,
    ),
    (
        ["COOPER COMPANIES INC"],
        ["COO"],
        "Said Jane Doe, COO and CFO. Cooper said.",
        ["COO and CFO"],
        1,
    ),
    (
        ["SALESFORCE COM INC"],
        ["CRM"],
        "The global leader in CRM. Salesforce said.",
        ["leader in CRM"],
        1,
    ),
    (["3M CO"], ["MMM"], "Sales of $3M and 3M said.", ["$3M"], 1),
    (
        ["AGILENT TECHNOLOGIES INC"],
        ["A"],
        "A stock split was declared. Agilent said.",
        ["A stock split"],
        1,
    ),
]


@pytest.mark.parametrize(("names", "tickers", "text", "kept", "hidden"), ORDINARY_WORDS)
def test_a_name_does_not_take_ordinary_words_with_it(names, tickers, text, kept, hidden):
    # A company's name is hidden and the same words in their ordinary sense
    # are not: a text with "the Company quarter" in it would read as nonsense
    # to the model that scores it.
    out = prepare(text, names=names, tickers=tickers)
    for words in kept:
        assert words in out
    assert out.count(A.COMPANY) == hidden


def test_a_lone_word_of_a_name_is_hidden_only_where_the_text_uses_it_as_the_name():
    names, tickers = ["TARGET CORP"], ["TGT"]
    out = prepare("Target Corporation said. Target. Our target is.", names=names, tickers=tickers)
    assert out == f"{A.COMPANY} said. {A.COMPANY}. Our target is."
    # A short word that begins a sentence is the name only if the text shows it elsewhere.
    names = ["FIFTH THIRD BANCORP"]
    assert prepare("Third quarter sales rose.", names=names) == "Third quarter sales rose."
    out = prepare("Third quarter sales rose, said Third's chief.", names=names)
    assert out == f"{A.COMPANY} quarter sales rose, said {A.COMPANY}'s chief."
    # A company that writes its own name small is hidden in small letters too.
    out = prepare(
        "lululemon athletica inc. said lululemon's sales grew at lululemon.",
        names=["lululemon athletica inc."],
    )
    assert out == f"{A.COMPANY} said {A.COMPANY}'s sales grew at {A.COMPANY}."


def test_only_a_short_legal_ending_takes_the_full_stop():
    names = ["WALT DISNEY CO"]
    out = prepare("The Walt Disney Company. Disney's parks grew.", names=names)
    assert out == f"{A.COMPANY}. {A.COMPANY}'s parks grew."
    out = prepare("Walt Disney Co. said parks grew at Disney Inc. today.", names=names)
    assert out == f"{A.COMPANY} said parks grew at {A.COMPANY} today."


def test_a_name_made_only_of_legal_words_hides_nothing():
    out = prepare("The trust company grew.", names=["THE TRUST CO"], tickers=["TTC"])
    assert out == "The trust company grew."
    assert A.name_patterns(["Holdings Group Inc"]) == []
    # One everyday word of a name hides nothing alone; the name itself is still hidden.
    out = prepare(
        "Southern Company serves Southern California. The Southern Co. grew.",
        names=["SOUTHERN CO"],
        tickers=["SO"],
    )
    assert out == f"{A.COMPANY} serves Southern California. {A.COMPANY} grew."


REAL_NAMES = [
    # (names as the SEC and Sharadar have them, tickers, text, what must be gone)
    (["WALT DISNEY CO"], ["DIS"], "Disney's parks grew. The Walt Disney Company said", "Disney"),
    (["VERIZON COMMUNICATIONS INC"], ["VZ"], "Verizon added customers.", "Verizon"),
    (["HONEYWELL INTERNATIONAL INC"], ["HON"], "Honeywell said orders rose.", "Honeywell"),
    (["GENERAL ELECTRIC CO"], ["GE"], "GE said GE's orders rose. General Electric", "GE"),
    (["GENERAL MOTORS CO"], ["GM"], "General Motors Company (NYSE:GM) and GM's", "General Motors"),
    (["HP INC"], ["HPQ"], "HP shipped more PCs.", "HP"),
    (["3M CO"], ["MMM"], "3M Company (NYSE: MMM) said 3M's sales", "3M"),
    (["JOHNSON & JOHNSON"], ["JNJ"], "Johnson & Johnson said; J&J; Johnson and Johnson", "J"),
    (["PROCTER & GAMBLE Co"], ["PG"], "Procter & Gamble (NYSE:PG) P&G said", "P&G"),
    (["INTERNATIONAL BUSINESS MACHINES CORP"], ["IBM"], "IBM said IBM's cloud grew.", "IBM"),
    (["MCDONALDS CORP"], ["MCD"], "McDonald's Corporation; McDonald\u2019s said", "McDonald"),
    (["LOWES COMPANIES INC"], ["LOW"], "Lowe's Companies, Inc. Lowe\u2019s said", "Lowe"),
    (["US BANCORP \\DE\\"], ["USB"], "U.S. Bancorp said. US Bancorp", "Bancorp"),
    (["E TRADE FINANCIAL CORP"], ["ETFC"], "E*TRADE Financial Corporation. E*TRADE said", "TRADE"),
    (["YUM BRANDS INC"], ["YUM"], "Yum! Brands, Inc. said Yum! grew.", "Yum"),
    (["Mondelez International, Inc."], ["MDLZ"], "Mondel\u0113z International said", "Mondel"),
    (["lululemon athletica inc."], ["LULU"], "lululemon athletica inc. said lululemon's", "lulu"),
    (["AMAZON COM INC"], ["AMZN"], "Amazon.com, Inc. today. Amazon announced", "Amazon"),
    (["COCA COLA CO"], ["KO"], "The Coca-Cola Company; Coca\u2011Cola said", "Coca"),
    (["WAL MART STORES INC"], ["WMT"], "Wal-Mart Stores, Inc. said Wal-Mart's", "Wal"),
    (
        ["EXXON MOBIL CORP"],
        ["XOM"],
        "Exxon Mobil Corporation. ExxonMobil said. Exxon expects",
        "Exxon",
    ),
    (["BERKSHIRE HATHAWAY INC"], ["BRK.B"], "BRK.B and BRK-B shares; Berkshire said", "BRK"),
    (["ACME HOLDINGS INC"], ["ACME"], "AcmeCare launched. See acme.com/ir", "cme"),
    (["TEXAS INSTRUMENTS INC"], ["TXN"], "Texas Instruments Incorporated said", "Instruments"),
]


@pytest.mark.parametrize(("names", "tickers", "text", "gone"), REAL_NAMES)
def test_names_as_they_are_really_written_are_hidden(names, tickers, text, gone):
    out = prepare(text, names=names, tickers=tickers)
    assert gone not in out
    assert A.COMPANY in out or A.LINK in out


def test_hiding_a_name_leaves_the_words_around_it_readable():
    out = prepare("Texas Instruments said in Dallas, Texas.", names=["TEXAS INSTRUMENTS INC"])
    assert out == f"{A.COMPANY} said in Dallas, Texas."
    out = prepare("News Corp News Release: the news was good.", names=["NEWS CORP"])
    assert out == f"{A.COMPANY} News Release: the news was good."
    out = prepare("GE said at 5:00 PM ET in Boston, MA.", names=["GENERAL ELECTRIC CO"])
    assert out == f"{A.COMPANY} said at 5:00 PM ET in Boston, MA."
    out = prepare("Acme co-founder Jane Doe of Acme Company spoke.")
    assert out == f"{A.COMPANY} co-founder Jane Doe of {A.COMPANY} spoke."


def test_stock_symbols_are_hidden_with_and_without_their_exchange():
    text = (
        "Acme Holdings (NASDAQ: ACME) and (NYSE:ACME, TSX: ACM). Shares of ACME rose. NYSE: ACME."
    )
    out = prepare(text)
    assert "ACME" not in out
    assert f"({A.SYMBOL})" in out
    assert out.endswith(f"{A.SYMBOL}.")


def test_a_symbol_that_is_a_common_word_or_very_short_is_only_hidden_beside_its_exchange():
    out = prepare(
        "ALL employees and IT staff (NYSE: ALL) were told.",
        names=["ZED CORP"],
        tickers=["ALL", "IT"],
    )
    assert out == f"ALL employees and IT staff ({A.SYMBOL}) were told."


def test_numbered_sharadar_symbols_are_hidden_by_their_letters():
    out = prepare("Shares of ABCD trade freely.", names=["ZED CORP"], tickers=["ABCD1"])
    assert out == f"Shares of {A.COMPANY} trade freely."


def test_links_emails_and_phone_numbers_are_hidden():
    text = (
        "See www.acme-holdings.com/investors or https://ir.example.org/q3. "
        "Contact ir@acme.com or (408) 555-1234, 1-800-555-0000."
    )
    out = prepare(text)
    assert out == (f"See {A.LINK} or {A.LINK}. Contact {A.LINK} or {A.PHONE}, {A.PHONE}.")


def test_years_become_distances_from_the_year_of_the_announcement():
    text = (
        "Results for the quarter ended September 30, 2017, against 2016. For 2018 and "
        "2016-2017 we expect growth. FY2017, FY17, Q3'17 and Q4 18 are fiscal periods."
    )
    out = prepare(text)
    assert "201" not in out
    assert "September 30, year T, against year T-1." in out
    assert "For year T+1 and year T-1 to year T we expect" in out
    assert "FY year T, FY year T, Q3 year T and Q4 year T+1 are" in out


def test_short_years_beside_a_quarter_or_a_month_are_hidden():
    text = "3Q 17; Q3 17 vs Q3 16; Dec-17; 30-Sep-17; Q4/17; Q3FY17; FYE17; FY09; since FY05."
    out = prepare(text)
    assert out == (
        "3Q year T; Q3 year T vs Q3 year T-1; Dec year T; 30-Sep year T; Q4 year T; "
        f"Q3FY year T; FYE year T; FY {A.OTHER_YEAR}; since FY {A.OTHER_YEAR}."
    )
    # A number after a quarter that is no year, or is followed by what it counts, stays.
    kept = "In Q1 20 new stores opened and in Q4 15% more. Q2 44 of them closed."
    assert prepare(kept) == kept


def test_counts_that_look_like_years_are_kept():
    text = (
        "We will cut approximately 2000 jobs and close 1950 outlets. We serve 2000+ "
        "dealers and delivered 2020 megawatt-hours."
    )
    assert prepare(text) == text
    assert prepare("Growth over 2016 was strong.") == "Growth over year T-1 was strong."


def test_numbers_that_are_not_years_are_kept():
    text = "Revenue was $2,017 million, or 2017.5 units, up 2015% on 12017 orders at $2018 each."
    assert prepare(text) == text
    text = "About 2000 employees at 2000 Purchase Street; the Russell 2000; Q4 15% and Q1 20 new."
    assert prepare(text) == text


def test_a_year_far_from_the_announcement_gives_no_distance_away():
    # "The Reform Act of year T-22" would tell the model the year at once.
    out = prepare(
        "the Private Securities Litigation Reform Act of 1995 and the Securities Act of 1933. "
        "Founded in 1923. The Sarbanes-Oxley Act of 2016. Notes due 2027 and 2055."
    )
    assert out == (
        f"the Private Securities Litigation Reform Act of {A.OTHER_YEAR} and the Securities "
        f"Act of {A.OTHER_YEAR}. Founded in {A.OTHER_YEAR}. The Sarbanes-Oxley Act of "
        f"{A.OTHER_YEAR}. Notes due year T+10 and {A.OTHER_YEAR}."
    )
    assert A.OTHER_YEAR in A.PROMPT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("October 26,2017", "October 26, year T"),
        ("Sept.2017", "Sept. year T"),
        ("As of 12/31/2017 and 12/31/17.", "As of 12/31 of year T and 12/31 of year T."),
        ("on 10-26-17.", "on 10/26 of year T."),
        ("dated 2017-10-26", "dated 10/26 of year T"),
        ("09.30.2016", "09/30 of year T-1"),
        ("December 31, '17", "December 31, year T"),
        ("fiscal year '18", "fiscal year year T+1"),
        ("fiscal 2017-18", "fiscal year T to year T+1"),
        ("the 2017/18 season", "the year T to year T+1 season"),
        ("FY17-18", "FY year T to year T+1"),
        (
            "CY17, 2H17, 3Q17, Q3-17, FQ3'17",
            "CY year T, 2H year T, 3Q year T, Q3 year T, FQ3 year T",
        ),
        ("FY2017E and 2018E", "FY year T E and year T+1 E"),
        ("2017-10 notes", "year T -10 notes"),
    ],
)
def test_the_ways_a_year_is_written_are_all_hidden(text, expected):
    assert prepare(text) == expected


def test_bullet_points_of_highlights_are_not_taken_for_a_table():
    text = (
        "Third quarter highlights:\n"
        "- GAAP EPS $1.20 vs $1.05, +14%\n"
        "- Revenue $1,204 vs $1,075, +12%\n"
        "- Margin 31.0% vs 29.5%\n"
        "- Orders 2,400 vs 2,100\n"
        "\u2022 Cash 900 vs 700"
    )
    assert A.drop_number_tables(text) == text


def test_a_two_digit_number_far_from_the_year_is_not_a_year():
    assert prepare("Q3 80 units shipped.") == "Q3 80 units shipped."


TABLE = """Revenue was $1,204 million in the quarter, up 12% from $1,075 million.
CONDENSED STATEMENTS OF INCOME
(in millions)  2017  2016
Revenue  1,204  1,075
Cost of revenue  600  560

Gross profit  604  515
Operating income  204  135
Net income  $150  $100
Management will hold a call today."""


def test_tables_of_numbers_are_left_out_and_sentences_with_numbers_are_kept():
    out = A.drop_number_tables(TABLE)
    assert "Revenue was $1,204 million in the quarter" in out
    assert "Management will hold a call today." in out
    assert out.count(A.TABLE_NOTE) == 1
    assert "Gross profit" not in out and "Net income" not in out


def test_a_few_rows_of_numbers_are_not_a_table():
    text = "Highlights:\nRevenue  1,204  1,075\nNet income  150  100\nThat is all."
    assert A.drop_number_tables(text) == text


def test_a_long_text_is_cut_at_the_end_of_a_line_and_marked():
    text = "\n".join(f"Sentence number {i} says that business was steady." for i in range(400))
    out = prepare(text, max_chars=2000)
    body, _, note = out.rpartition("\n")
    assert note == A.CUT_NOTE
    assert 1600 <= len(body) <= 2000
    assert body.endswith("steady.")
    assert prepare(text, max_chars=10**6) == text


def test_preparing_is_the_same_every_time_and_keeps_short_texts_whole():
    text = "Acme Holdings Inc. (NYSE: ACME) raised its forecast for 2017."
    once = prepare(text)
    assert once == prepare(text)
    assert once == f"{A.COMPANY} ({A.SYMBOL}) raised its forecast for year T."


def test_the_default_length_is_part_of_the_published_constants():
    # The stored name of a set of scores holds these; a change must be deliberate.
    assert (A.PROMPT_VERSION, A.MAX_CHARS) == (1, 10_000)


# --- the daily table -----------------------------------------------------------------------
DAYS = pd.bdate_range("2021-01-01", "2021-12-31")


def make_prices(tickers=("AAA", "BBB"), days=DAYS, listed=None) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([days, list(tickers)], names=["date", "ticker"])
    prices = pd.DataFrame({"close": 1.0}, index=index)
    if listed is not None:
        prices["in_universe"] = listed(index)
    return prices


def scored(*rows) -> pd.DataFrame:
    """Rows of (ticker, filed, kind, tone, surprise, outlook, hype, risk)."""
    return pd.DataFrame(rows, columns=["ticker", "filed", "kind", *A.FIELDS]).assign(
        filed=lambda table: pd.to_datetime(table["filed"])
    )


def at(panel: pd.DataFrame, day: str, ticker: str, column: str) -> float:
    return float(panel.loc[(pd.Timestamp(day), ticker), column])


def test_an_announcement_shows_from_the_day_after_it_was_filed():
    prices = make_prices()
    # 2021-03-10 is a Wednesday.
    panel, _ = A.build_panel(prices, scored(("AAA", "2021-03-10", A.EARNINGS, 2, 1, -1, 1, 0)))
    assert np.isnan(at(panel, "2021-03-09", "AAA", "earn_text_tone"))
    assert np.isnan(at(panel, "2021-03-10", "AAA", "earn_text_tone"))  # the filing day itself
    assert at(panel, "2021-03-11", "AAA", "earn_text_tone") == 2
    assert at(panel, "2021-03-11", "AAA", "earn_text_surprise") == 1
    assert at(panel, "2021-03-11", "AAA", "earn_text_outlook") == -1
    assert at(panel, "2021-03-11", "AAA", "earn_text_hype") == 1
    assert at(panel, "2021-03-11", "AAA", "earn_text_risk") == 0
    assert at(panel, "2021-03-11", "AAA", "earn_text_age") == 1
    assert at(panel, "2021-03-15", "AAA", "earn_text_age") == 5  # calendar days
    assert panel.xs("BBB", level="ticker")[list(A.EARNINGS_COLUMNS)].isna().all().all()


def test_an_announcement_filed_on_a_weekend_shows_on_the_next_trading_day():
    panel, _ = A.build_panel(
        make_prices(), scored(("AAA", "2021-03-13", A.EARNINGS, 1, 0, 0, 0, 0))
    )
    assert np.isnan(at(panel, "2021-03-12", "AAA", "earn_text_tone"))
    assert at(panel, "2021-03-15", "AAA", "earn_text_age") == 2


def test_a_results_announcement_expires():
    panel, _ = A.build_panel(
        make_prices(), scored(("AAA", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0))
    )
    last = pd.Timestamp("2021-03-10") + pd.Timedelta(days=A.EARNINGS_STALE_DAYS)
    assert last == pd.Timestamp("2021-07-08")
    assert at(panel, "2021-07-08", "AAA", "earn_text_tone") == 2
    assert at(panel, "2021-07-08", "AAA", "earn_text_age") == A.EARNINGS_STALE_DAYS
    assert np.isnan(at(panel, "2021-07-09", "AAA", "earn_text_tone"))
    assert np.isnan(at(panel, "2021-07-09", "AAA", "earn_text_age"))


def test_the_newer_announcement_replaces_the_older_and_the_change_in_tone_is_shown():
    panel, _ = A.build_panel(
        make_prices(),
        scored(
            ("AAA", "2021-02-10", A.EARNINGS, -1, 0, 0, 0, 0),
            ("AAA", "2021-05-12", A.EARNINGS, 2, 0, 0, 0, 0),
        ),
    )
    assert at(panel, "2021-05-12", "AAA", "earn_text_tone") == -1
    assert np.isnan(at(panel, "2021-05-12", "AAA", "earn_text_tone_change"))  # the first one
    assert at(panel, "2021-05-13", "AAA", "earn_text_tone") == 2
    assert at(panel, "2021-05-13", "AAA", "earn_text_tone_change") == 3


def test_the_change_in_tone_needs_the_announcement_of_the_quarter_before():
    gap = A.PREVIOUS_WITHIN_DAYS + 1
    first = pd.Timestamp("2021-09-01") - pd.Timedelta(days=gap)
    panel, _ = A.build_panel(
        make_prices(days=pd.bdate_range("2020-06-01", "2021-12-31")),
        scored(
            ("AAA", first, A.EARNINGS, -1, 0, 0, 0, 0),
            ("AAA", "2021-09-01", A.EARNINGS, 2, 0, 0, 0, 0),
        ),
    )
    assert at(panel, "2021-09-02", "AAA", "earn_text_tone") == 2
    assert np.isnan(at(panel, "2021-09-02", "AAA", "earn_text_tone_change"))


def test_other_announcements_are_averaged_over_the_days_before():
    panel, _ = A.build_panel(
        make_prices(),
        scored(
            ("AAA", "2021-03-01", A.OTHER, 2, 0, 1, 0, 0),
            ("AAA", "2021-03-10", A.OTHER, -1, 0, -1, 0, 2),
            ("BBB", "2021-03-10", A.OTHER, 1, 0, 0, 0, 1),
        ),
    )
    assert at(panel, "2021-03-01", "AAA", "news_text_count") == 0
    assert np.isnan(at(panel, "2021-03-01", "AAA", "news_text_tone"))
    assert at(panel, "2021-03-02", "AAA", "news_text_count") == 1
    assert at(panel, "2021-03-02", "AAA", "news_text_tone") == 2
    assert at(panel, "2021-03-11", "AAA", "news_text_count") == 2
    assert at(panel, "2021-03-11", "AAA", "news_text_tone") == 0.5
    assert at(panel, "2021-03-11", "AAA", "news_text_outlook") == 0
    assert at(panel, "2021-03-11", "AAA", "news_text_risk") == 1
    assert at(panel, "2021-03-11", "BBB", "news_text_tone") == 1  # each company its own
    # The first leaves the window 30 days after it was filed, the second later.
    assert at(panel, "2021-03-31", "AAA", "news_text_count") == 2
    assert at(panel, "2021-04-01", "AAA", "news_text_count") == 1
    assert at(panel, "2021-04-01", "AAA", "news_text_tone") == -1
    assert at(panel, "2021-04-09", "AAA", "news_text_count") == 1
    assert at(panel, "2021-04-12", "AAA", "news_text_count") == 0


def test_the_news_columns_agree_with_a_slow_count():
    rng = np.random.default_rng(3)
    tickers = ("AAA", "BBB", "CCC")
    prices = make_prices(tickers)
    days = pd.date_range("2020-12-01", "2021-12-31")
    rows = [
        (rng.choice(tickers), rng.choice(days), A.OTHER, *rng.integers(-2, 3, 3), 0, 0)
        for _ in range(150)
    ]
    table = scored(*rows)
    panel, _ = A.build_panel(prices, table)
    clean, _ = A.clean_scored(table)
    for day, ticker in list(prices.index[:: len(prices) // 60]):
        window = clean[
            (clean["ticker"] == ticker)
            & (clean["filed"] < day)
            & (clean["filed"] >= day - pd.Timedelta(days=A.NEWS_WINDOW_DAYS))
        ]
        assert panel.loc[(day, ticker), "news_text_count"] == window["n"].sum()
        if len(window):
            assert panel.loc[(day, ticker), "news_text_tone"] == pytest.approx(
                np.average(window["tone"], weights=window["n"]), abs=1e-6
            )
        else:
            assert np.isnan(panel.loc[(day, ticker), "news_text_tone"])


def test_two_announcements_of_one_kind_on_one_day_are_averaged():
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-10", A.EARNINGS, 0, 0, 0, 0, 2),
        ("AAA", "2021-03-10", A.OTHER, -2, 0, 0, 0, 0),
    )
    panel, notes = A.build_panel(make_prices(), table)
    assert notes["same_day"] == 1
    assert notes["earnings_used"] == 1 and notes["other_used"] == 1
    assert at(panel, "2021-03-11", "AAA", "earn_text_tone") == 1
    assert at(panel, "2021-03-11", "AAA", "earn_text_risk") == 1
    assert at(panel, "2021-03-11", "AAA", "news_text_tone") == -2


def test_rows_of_days_a_stock_may_not_be_traded_are_blank():
    def listed(index):
        late = index.get_level_values("date") >= "2021-04-01"
        return (index.get_level_values("ticker") == "BBB") | late

    prices = make_prices(listed=listed)
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-10", A.OTHER, 1, 0, 0, 0, 0),
    )
    panel, _ = A.build_panel(prices, table)
    assert panel.loc[(pd.Timestamp("2021-03-31"), "AAA")].isna().all()  # the count too
    assert at(panel, "2021-04-01", "AAA", "earn_text_tone") == 2
    assert at(panel, "2021-04-01", "AAA", "news_text_count") == 1
    assert at(panel, "2021-03-31", "BBB", "news_text_count") == 0


def test_the_table_has_only_the_columns_of_the_kinds_that_were_scored():
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-10", A.OTHER, 1, 0, 0, 0, 0),
    )
    prices = make_prices()
    both, _ = A.build_panel(prices, table)
    assert list(both.columns) == list(A.COLUMNS)
    assert both.index.equals(prices.index)
    assert set(both.dtypes) == {np.dtype("float32")}
    only, _ = A.build_panel(prices, table, kinds=(A.EARNINGS,))
    assert list(only.columns) == list(A.EARNINGS_COLUMNS) == list(A.columns_for((A.EARNINGS,)))
    assert only.equals(both[list(A.EARNINGS_COLUMNS)])
    news, _ = A.build_panel(prices, table, kinds=(A.OTHER,))
    assert list(news.columns) == list(A.NEWS_COLUMNS)
    with pytest.raises(A.AnnouncementsError, match="kinds"):
        A.build_panel(prices, table, kinds=("rumours",))
    with pytest.raises(A.AnnouncementsError, match="kinds"):
        A.build_panel(prices, table, kinds=())


def test_a_kind_without_any_announcement_still_gives_its_columns():
    panel, _ = A.build_panel(make_prices(), scored(("AAA", "2021-03-10", A.OTHER, 1, 0, 0, 0, 0)))
    assert panel[list(A.EARNINGS_COLUMNS)].isna().all().all()
    assert at(panel, "2021-03-11", "AAA", "news_text_count") == 1


def test_announcements_of_companies_outside_the_prices_are_ignored():
    table = scored(
        ("ZZZ", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-10", A.EARNINGS, 2, 0, 0, 0, 0),
    )
    panel, notes = A.build_panel(make_prices(), table)
    assert notes["earnings_used"] == 2  # counted before the prices are looked at
    assert at(panel, "2021-03-11", "AAA", "earn_text_tone") == 2
    assert panel.xs("BBB", level="ticker")["earn_text_tone"].isna().all()


def test_a_results_announcement_without_scores_blanks_the_scores_and_keeps_the_age():
    # The second quarter's announcement had no press release that could be
    # scored. The first quarter's scores must not stand in for it.
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 1, 1, 0, 0),
        ("AAA", "2021-09-08", A.EARNINGS, -1, 0, 0, 0, 0),
    )
    table.loc[len(table)] = ["AAA", pd.Timestamp("2021-06-09"), A.EARNINGS, *[np.nan] * 5]
    panel, notes = A.build_panel(make_prices(), table)
    assert notes["earnings_used"] == 2
    assert notes["earnings_without_score"] == 1
    assert at(panel, "2021-06-09", "AAA", "earn_text_tone") == 2
    assert np.isnan(at(panel, "2021-06-10", "AAA", "earn_text_tone"))
    assert np.isnan(at(panel, "2021-06-10", "AAA", "earn_text_hype"))
    assert at(panel, "2021-06-10", "AAA", "earn_text_age") == 1
    # ... and the third quarter has no change in tone: the one before has no tone.
    assert at(panel, "2021-09-09", "AAA", "earn_text_tone") == -1
    assert np.isnan(at(panel, "2021-09-09", "AAA", "earn_text_tone_change"))
    check = A.check_point_in_time(make_prices(), table, panel)
    assert check["ok"]


def test_a_second_filing_of_the_same_quarter_without_scores_does_not_wipe_the_scores():
    # Slides or a correction filed under the same item a week after the press
    # release: the scores of the release stay. A quarter later they would not.
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 1, 1, 0, 0),
        ("AAA", "2021-03-12", A.OTHER, -2, 0, 0, 0, 0),
    )
    table.loc[len(table)] = ["AAA", pd.Timestamp("2021-03-17"), A.EARNINGS, *[np.nan] * 5]
    prices = make_prices()
    panel, notes = A.build_panel(prices, table)
    assert notes["earnings_without_score"] == 0
    assert at(panel, "2021-03-18", "AAA", "earn_text_tone") == 2
    assert at(panel, "2021-03-18", "AAA", "earn_text_age") == 8
    assert A.check_point_in_time(prices, table, panel)["ok"]
    # Only a scored results announcement counts, not other scored news before it.
    table = scored(("AAA", "2021-03-12", A.OTHER, -2, 0, 0, 0, 0))
    table.loc[len(table)] = ["AAA", pd.Timestamp("2021-03-17"), A.EARNINGS, *[np.nan] * 5]
    panel, notes = A.build_panel(prices, table)
    assert notes["earnings_without_score"] == 1
    assert at(panel, "2021-03-18", "AAA", "earn_text_age") == 1
    # The limit lies well inside a quarter.
    assert 20 <= A.SAME_QUARTER_DAYS <= 60


def test_the_count_of_other_announcements_counts_each_one():
    # Two on one day are two announcements, and the mean weighs them so.
    table = scored(
        ("AAA", "2021-03-10", A.OTHER, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-10", A.OTHER, 2, 0, 0, 0, 0),
        ("AAA", "2021-03-12", A.OTHER, -1, 0, 0, 0, 0),
    )
    panel, _ = A.build_panel(make_prices(), table)
    assert at(panel, "2021-03-11", "AAA", "news_text_count") == 2
    assert at(panel, "2021-03-15", "AAA", "news_text_count") == 3
    assert at(panel, "2021-03-15", "AAA", "news_text_tone") == 1


def test_a_company_whose_announcements_were_never_looked_for_is_blank_not_quiet():
    prices = make_prices(("AAA", "BBB"))
    table = scored(("AAA", "2021-03-10", A.OTHER, 2, 0, 0, 0, 0))
    panel, _ = A.build_panel(prices, table, covered=["AAA"])
    assert at(panel, "2021-03-15", "AAA", "news_text_count") == 1
    assert at(panel, "2021-06-15", "AAA", "news_text_count") == 0
    assert panel.xs("BBB", level="ticker").isna().all().all()
    assert A.check_point_in_time(prices, table, panel, covered=["AAA"])["ok"]
    # Without the list every company in the prices is taken as looked for.
    panel, _ = A.build_panel(prices, table)
    assert at(panel, "2021-03-15", "BBB", "news_text_count") == 0


def test_a_scored_release_beside_an_unscored_one_on_the_same_day_is_used():
    table = scored(("AAA", "2021-03-10", A.EARNINGS, 2, 1, 1, 0, 0))
    table.loc[len(table)] = ["AAA", pd.Timestamp("2021-03-10"), A.EARNINGS, *[np.nan] * 5]
    panel, notes = A.build_panel(make_prices(), table)
    assert at(panel, "2021-03-11", "AAA", "earn_text_tone") == 2
    assert notes["earnings_without_score"] == 0


def test_another_announcement_without_scores_is_not_counted():
    table = scored(("AAA", "2021-03-10", A.OTHER, 2, 0, 1, 0, 0))
    table.loc[len(table)] = ["AAA", pd.Timestamp("2021-03-11"), A.OTHER, *[np.nan] * 5]
    panel, _ = A.build_panel(make_prices(), table)
    assert at(panel, "2021-03-15", "AAA", "news_text_count") == 1


def test_the_change_in_tone_is_never_against_two_quarters_back():
    # Quarters are about 91 days apart: the limit lies between one and two.
    assert 91 + 40 <= A.PREVIOUS_WITHIN_DAYS < 182 - 40


def test_news_values_do_not_depend_on_the_other_stocks_in_the_table():
    # Three announcements on one day give means in thirds. A running total over
    # all stocks would give AAA another last digit when BBB's rows are removed,
    # and the look-ahead check, which builds the table again from fewer rows,
    # would call that a leak.
    rows = []
    for ticker in ("AAA", "BBB", "CCC", "DDD"):
        for day, tones in (
            ("2021-03-10", (1, 2, 2)),
            ("2021-03-24", (-1, 0, 2)),
            ("2021-06-02", (1, 1, 2)),
        ):
            rows.extend((ticker, day, A.OTHER, tone, 0, tone, 0, 1) for tone in tones)
    table = scored(*rows)
    prices = make_prices(tickers=("AAA", "BBB", "CCC", "DDD"))
    panel, _ = A.build_panel(prices, table)
    alone, _ = A.build_panel(make_prices(tickers=("DDD",)), table[table["ticker"] == "DDD"])
    both = panel.xs("DDD", level="ticker", drop_level=False)
    pd.testing.assert_frame_equal(both, alone, check_exact=True)
    assert A.check_point_in_time(prices, table, panel)["ok"]
    assert at(panel, "2021-03-11", "AAA", "news_text_tone") == pytest.approx(5 / 3, abs=1e-6)


def test_what_is_left_showing_is_found_for_a_person_to_read():
    names, tickers = ["COCA COLA CO"], ["KO"]
    shown = prepare(
        "Coca-Cola grew in 2017. Coke and Sprite sold well.", names=names, tickers=tickers
    )
    assert A.left_showing(shown, names, tickers) == {"names": [], "years": []}
    left = A.left_showing("Shares of Coca Cola rose in 2017, said ACME.", names, ["ACME"])
    assert len(left["names"]) == 3 and "Coca" in left["names"][0]  # Coca, Cola, ACME
    assert len(left["years"]) == 1 and "2017" in left["years"][0]
    # An everyday word of a name is not reported, nor a number with a currency sign.
    assert A.left_showing("Our target is $2,017.", ["TARGET CORP"], ["TGT"]) == {
        "names": [],
        "years": [],
    }


def test_a_scored_table_that_is_not_one_is_explained():
    with pytest.raises(A.AnnouncementsError, match="tone"):
        A.build_panel(make_prices(), pd.DataFrame({"ticker": [], "filed": [], "kind": []}))
    bad = scored(("AAA", "2021-03-10", "rumour", 2, 0, 0, 0, 0))
    with pytest.raises(A.AnnouncementsError, match="rumour"):
        A.build_panel(make_prices(), bad)


def test_the_order_of_the_price_rows_does_not_matter():
    table = scored(
        ("AAA", "2021-03-10", A.EARNINGS, 2, 1, 0, 0, 0),
        ("BBB", "2021-04-10", A.OTHER, -1, 0, 0, 0, 1),
    )
    prices = make_prices()
    shuffled = prices.sample(frac=1.0, random_state=1)
    straight, _ = A.build_panel(prices, table)
    mixed, _ = A.build_panel(shuffled, table)
    assert mixed.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(mixed.sort_index(), straight.sort_index())


# --- the check on the finished table -------------------------------------------------------
def random_scores(tickers, seed=0, n=120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-10-01", "2021-12-31")
    rows = [
        (
            rng.choice(tickers),
            rng.choice(days),
            rng.choice(A.KINDS),
            *rng.integers(-2, 3, 3),
            *rng.integers(0, 3, 2),
        )
        for _ in range(n)
    ]
    return scored(*rows)


def test_the_check_passes_on_the_table_as_built():
    tickers = ("AAA", "BBB", "CCC", "DDD")
    prices = make_prices(tickers)
    table = random_scores(tickers)
    panel, _ = A.build_panel(prices, table)
    found = A.check_point_in_time(prices, table, panel)
    assert found["ok"] and not found["violations"]
    assert len(found["cuts"]) == 5 and found["tickers"] == 4
    assert found["n_compared"] > 1000


def test_the_check_catches_a_table_that_shows_an_announcement_on_its_filing_day():
    tickers = ("AAA", "BBB", "CCC", "DDD")
    prices = make_prices(tickers)
    table = random_scores(tickers)
    # The table as it would be if every announcement were known one day early.
    early = table.assign(filed=table["filed"] - pd.Timedelta(days=1))
    leaky, _ = A.build_panel(prices, early)
    found = A.check_point_in_time(prices, table, leaky)
    assert not found["ok"]
    first = found["violations"][0]
    assert first["n_changed"] > 0 and first["first_ticker"] in tickers
    assert first["first_column"] in A.COLUMNS


def test_the_check_cuts_on_days_with_announcements_so_few_of_them_are_enough():
    # One announcement in the whole table, shown a day early. A cut on a day
    # without announcements could not see it.
    prices = make_prices()
    table = scored(("AAA", "2021-06-16", A.EARNINGS, 2, 1, 1, 0, 0))
    good, _ = A.build_panel(prices, table)
    found = A.check_point_in_time(prices, table, good)
    assert found["ok"] and "2021-06-16" in found["cuts"]
    early = table.assign(filed=table["filed"] - pd.Timedelta(days=1))
    leaky, _ = A.build_panel(prices, early)
    found = A.check_point_in_time(prices, table, leaky)
    assert not found["ok"]
    assert found["violations"][0]["first_column"].startswith("earn_text")


def test_the_check_catches_a_single_value_from_the_future():
    prices = make_prices()
    table = scored(
        ("AAA", "2021-02-10", A.EARNINGS, 1, 0, 0, 0, 0),
        ("AAA", "2021-08-11", A.EARNINGS, -2, 0, 0, 0, 0),
    )
    panel, _ = A.build_panel(prices, table, kinds=(A.EARNINGS,))
    assert A.check_point_in_time(prices, table, panel, kinds=(A.EARNINGS,))["ok"]
    cuts = A.check_point_in_time(prices, table, panel, kinds=(A.EARNINGS,))["cuts"]
    panel.loc[(pd.Timestamp(cuts[0]), "AAA"), "earn_text_tone"] = -2
    found = A.check_point_in_time(prices, table, panel, kinds=(A.EARNINGS,))
    assert not found["ok"]
    assert found["violations"][0]["first_column"] == "earn_text_tone"


def test_the_check_takes_an_even_sample_of_many_tickers():
    tickers = tuple(f"T{i:03d}" for i in range(30))
    prices = make_prices(tickers, days=DAYS[:60])
    table = scored(("T000", "2021-01-12", A.EARNINGS, 1, 0, 0, 0, 0))
    panel, _ = A.build_panel(prices, table)
    assert A.check_point_in_time(prices, table, panel, max_tickers=10)["tickers"] == 10
    assert A.check_point_in_time(prices, table, panel, max_tickers=None)["tickers"] == 30
    with pytest.raises(ValueError, match="not enough days"):
        A.check_point_in_time(prices.loc[DAYS[:3]], table, panel.loc[DAYS[:3]])


def test_the_columns_are_described_for_whoever_writes_features_from_them():
    text = A.describe_columns()
    assert all(f"- {name}: " in text for name in A.COLUMNS)
    assert "news_text" not in A.describe_columns((A.EARNINGS,))
    assert "before t" in A.RULE and "training" in A.HINDSIGHT_NOTE
