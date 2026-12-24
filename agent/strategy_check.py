"""Static check of strategy code before it is run.

Strategy files are written by the LLM. This check rejects code that tries to
read or write files, reach the network, start processes, or import anything
outside a small list of numeric libraries.

It also rejects fixed calendar dates. The LLM that writes these files has read
about the years it is being scored on, so a rule such as "after 2020-02-20" or
"in 2022" is hindsight, not research, and no replay of the code can detect it.
A strategy may use the calendar (month, weekday, days since some event it
computes from prices), but it may not name a point in history.

It is a guardrail, not a security boundary. A denylist over Python's AST can
be outwitted by determined code. The runner adds two more layers (restricted
builtins and a runtime audit hook), and the strategy process is only ever
handed prices from before the test period. To run code you actively distrust,
put the whole agent in a container.
"""

from __future__ import annotations

import ast
import re

MAX_SOURCE_BYTES = 100_000

# Top-level packages strategy code may import.
ALLOWED_IMPORTS = frozenset(
    {
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        # Optional: only there when PyTorch is installed (see OPTIONAL_IMPORTS).
        "torch",
        "math",
        "random",
        "copy",
        "statistics",
        "itertools",
        "functools",
        "collections",
        "dataclasses",
        "typing",
        "warnings",
        "__future__",
    }
)
# Allowed, but not installed with the agent. A strategy that imports one is
# turned away before it costs a run when the package is missing.
OPTIONAL_IMPORTS = {"torch": "pip install torch"}

# Sub-module names that open a route to files, the network or the interpreter.
BANNED_MODULE_PARTS = frozenset(
    {
        "io",
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "importlib",
        "builtins",
        "ctypes",
        "ctypeslib",
        "datasets",
        "externals",
        "hub",
        "f2py",
        "distutils",
        "testing",
        "multiprocessing",
        "pickle",
        "joblib",
        # PyTorch's routes to files, compilers and shared libraries. Its own
        # file reading and writing is done in C++, where the runner's audit
        # hook does not see it, so these are closed here by name.
        "serialization",
        "jit",
        "onnx",
        "export",
        "package",
        "distributed",
        "cpp_extension",
        "tensorboard",
        "model_zoo",
        "dlpack",
        "library",
        "classes",
        "ops",
        "fx",
        "profiler",
        "overrides",
        "storage",
        # Modules that the allowed standard modules import and so expose as an
        # attribute (typing.operator, dataclasses.inspect): each is a way to
        # fetch an attribute by its name as text, or to build code.
        "operator",
        "inspect",
        "types",
        "copyreg",
        "weakref",
    }
)

BANNED_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "memoryview",
    }
)

# Attribute names that read or write files, or hand back the interpreter.
BANNED_ATTRIBUTES = BANNED_MODULE_PARTS | frozenset(
    {
        "eval",
        "query",  # DataFrame.query evaluates a string, which the check cannot read
        "exec",
        "system",
        "popen",
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_hdf",
        "to_excel",
        "to_sql",
        "to_feather",
        "to_orc",
        "to_stata",
        "to_clipboard",
        "to_json",
        "to_html",
        "to_xml",
        "to_latex",
        "to_markdown",
        "to_string",  # with buf= it writes a file
        "tofile",
        "fromfile",
        "load",
        "loads",
        "loadtxt",
        "genfromtxt",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "memmap",
        # numpy's own ways to open a file by its path: np.lib.npyio.DataSource(None).open(path)
        # hands back the open file, NpzFile(path) an archive.
        "DataSource",
        "NpzFile",
        "dump",
        "dumps",
        "save_model",
        "model_to_string",
        "from_file",
        "load_library",
        "compile",
        "attrgetter",
        "methodcaller",
        "untyped_storage",
        "get_context",
        "set_start_method",
        "HDFStore",
        "ExcelWriter",
        "ExcelFile",
    }
)

# Attributes that lead from an object the code made itself (a generator, a
# coroutine, a caught exception) to the frames of whoever called it, and so to
# the harness's own variables: the real ticker names, the secret behind the
# relabelling and the replay dates, the sandbox itself.
STACK_ATTRIBUTES = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "cr_origin",
        "ag_frame",
        "ag_code",
        "ag_await",
        "tb_frame",
        "tb_next",
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_code",
        "f_trace",
    }
)
# Methods that read a template: text in which "{0.name}" fetches an attribute
# by its name, dunders and all. This check reads names, not text, so a
# template could spell anything it refuses. f-strings do the same job and are
# code this check can read.
TEMPLATE_ATTRIBUTES = frozenset({"format", "format_map", "vformat"})
# Functions that evaluate text as code: annotations written as strings are
# evaluated by these (functools.singledispatch does it when a function is
# registered by its annotation).
EVALUATING_ATTRIBUTES = frozenset(
    {
        "get_type_hints",
        "get_annotations",
        "evaluate_forward_ref",
        "ForwardRef",
        "singledispatch",
        "singledispatchmethod",
    }
)
# The only dunder attribute strategy code needs (for ``super().__init__()``).
ALLOWED_DUNDER_ATTRIBUTES = frozenset({"__init__"})
# Keyword arguments that start a process the sandbox does not hold: a PyTorch
# data loader told to spawn its workers instead of forking them.
BANNED_KEYWORDS = frozenset({"multiprocessing_context"})
# Whose private attributes (``self._net``) strategy code may use: its own
# objects'. On anything else a leading underscore is the inside of a library,
# and that is where the modules a library imported for itself are kept
# (``collections._sys``, ``random._os``, ``torch._C``).
OWN_OBJECTS = frozenset({"self", "cls"})

# --- fixed calendar dates ------------------------------------------------------
# Text that names a point in history: a year standing on its own ("2020",
# "2020-02-20", "March 2020"), a compact date ("20200220") or a year with a
# quarter or month code ("2020Q1"). A year glued to a name ("ret_2020d") is
# left alone.
_DATE_TEXT = re.compile(
    r"(?<![\w.])(?:19|20)\d{2}(?![\w.]|,\d)"  # a year on its own
    r"|(?<![\w.])(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])(?!\d)"  # 2020-02, 2020/2/20
    r"|(?<!\d)\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)\d{2}(?!\d)"  # 20/02/2020
    r"|(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"  # 20200220
    r"|(?<!\d)(?:19|20)\d{2}[-_ ]?(?:Q[1-4]|M(?:0[1-9]|1[0-2]))(?!\d)",  # 2020Q1, 2020M03
    re.IGNORECASE,
)
# Functions that build a date. A number from 1900 up, or text with a digit in
# it, passed to one is a fixed date, however it is put together.
DATE_CONSTRUCTORS = frozenset(
    {
        "Timestamp",
        "Period",
        "DatetimeIndex",
        "PeriodIndex",
        "to_datetime",
        "to_period",
        "date_range",
        "bdate_range",
        "period_range",
        "datetime64",
        "datetime",
        "date",
    }
)
# Attributes that turn a date into "which year is it" or into an absolute
# number, which is all a hindsight rule needs. Month, quarter, weekday and the
# like stay available.
YEAR_ATTRIBUTES = frozenset(
    {
        "year",
        "isocalendar",
        "strftime",
        "to_julian_date",
        "toordinal",
        "timestamp",
        "asi8",
        "to_period",
    }
)
DATE_HELP = (
    "Strategy code may not name a point in history, because you know what happened "
    "after it. Use windows relative to each row (shift, rolling, expanding) and the "
    "calendar fields month, quarter, dayofweek or day instead."
)


class StrategyError(Exception):
    """Strategy code was rejected. The message is shown to the LLM."""


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _is_private(name: str) -> bool:
    return name.startswith("_") and not _is_dunder(name)


def _refused_name(name: str) -> bool:
    """A name that may not be taken from a library, as an attribute or in a from-import."""
    return name in BANNED_ATTRIBUTES or name.startswith("read_")


def _other_refusal(name: str) -> str | None:
    """Why an attribute or imported name is refused for what it can reach, or None."""
    if name in STACK_ATTRIBUTES:
        return "it leads to the code that called yours"
    if name in TEMPLATE_ATTRIBUTES:
        return (
            "a template fetches attributes by name from text, which this check cannot "
            'read: write an f-string, f"{a}_{b}", or format(value, ".2f")'
        )
    if name in EVALUATING_ATTRIBUTES:
        return "it evaluates text as code"
    return None


def _check_module_path(dotted: str, lineno: int, problems: list[str]) -> None:
    parts = dotted.split(".")
    if parts[0] not in ALLOWED_IMPORTS:
        problems.append(
            f"line {lineno}: import of '{dotted}' is not allowed "
            f"(allowed: {', '.join(sorted(ALLOWED_IMPORTS - {'__future__'}))})"
        )
        return
    banned = [part for part in parts[1:] if part in BANNED_MODULE_PARTS or _is_private(part)]
    if banned:
        problems.append(f"line {lineno}: import of '{dotted}' is not allowed ('{banned[0]}')")


def _is_year_like(value: object) -> bool:
    """True for an integer that reads as a year (1900 to 2099) or as YYYYMMDD."""
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 1900 <= value <= 2099 or 1900_01_01 <= value <= 2099_12_31


def _could_spell_a_date(value: object) -> bool:
    """True for a constant that can be part of a date handed to a date function.

    Any number from 1900 up (a year, YYYYMMDD, seconds or nanoseconds since
    1970) and any text with a digit in it (which covers dates glued together
    from pieces). Small numbers, such as ``periods=5``, and format strings
    such as ``"%Y-%m-%d"`` or ``"D"`` pass.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value >= 1900
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    return isinstance(value, str) and any(char.isdigit() for char in value)


def _docstrings(tree: ast.AST) -> set[int]:
    """Ids of string constants that are bare statements (docstrings): they do nothing."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _date_problems(tree: ast.AST) -> list[str]:
    """Fixed calendar dates in the code: date-like text, built dates, year lookups."""
    problems: list[str] = []
    inert = _docstrings(tree)
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            if id(node) in inert:
                continue
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            if _DATE_TEXT.search(text):
                shown = text if len(text) <= 40 else text[:37] + "..."
                problems.append(f"line {lineno}: the text {shown!r} names a fixed calendar date")
        elif isinstance(node, ast.Call) and _call_name(node.func) in DATE_CONSTRUCTORS:
            arguments = list(node.args) + [keyword.value for keyword in node.keywords]
            for argument in arguments:
                if any(
                    isinstance(inner, ast.Constant) and _could_spell_a_date(inner.value)
                    for inner in ast.walk(argument)
                ):
                    problems.append(
                        f"line {lineno}: {_call_name(node.func)}(...) is given a fixed date"
                    )
                    break
        elif isinstance(node, ast.JoinedStr):
            # f"{2020}-02-20": the year is a number inside an f-string.
            if any(
                isinstance(inner, ast.Constant) and _is_year_like(inner.value)
                for inner in ast.walk(node)
            ):
                problems.append(f"line {lineno}: an f-string is given a fixed year")
        elif isinstance(node, ast.Attribute) and node.attr in YEAR_ATTRIBUTES:
            problems.append(
                f"line {lineno}: use of '.{node.attr}' reads the year or the absolute date"
            )
    if problems:
        problems.append(DATE_HELP)
    return problems


def imported_packages(source: str) -> set[str]:
    """The top-level packages a strategy file imports. Empty for code that does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def _bare_eval_calls(tree: ast.AST) -> set[int]:
    """Ids of the ``x.eval`` in every ``x.eval()`` that is called with no argument.

    That is how a PyTorch module is switched to inference. What the check is
    there to stop is ``DataFrame.eval("...")``, which runs the text it is
    given, and that needs an argument.
    """
    return {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "eval"
        and not node.args
        and not node.keywords
    }


def find_problems(source: str) -> list[str]:
    """Return the reasons this source is rejected. Empty means it passed."""
    if len(source.encode("utf-8", errors="replace")) > MAX_SOURCE_BYTES:
        return [f"strategy file is larger than {MAX_SOURCE_BYTES} bytes"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]

    problems: list[str] = []
    bare_eval = _bare_eval_calls(tree)
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module_path(alias.name, lineno, problems)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"line {lineno}: relative imports are not allowed")
                continue
            module = node.module or ""
            _check_module_path(module, lineno, problems)
            for alias in node.names:
                if alias.name == "*":
                    problems.append(f"line {lineno}: 'from {module} import *' is not allowed")
                elif (
                    _refused_name(alias.name)
                    or _is_dunder(alias.name)
                    or _is_private(alias.name)
                    or _other_refusal(alias.name)
                ):
                    problems.append(
                        f"line {lineno}: importing '{alias.name}' from '{module}' is not allowed"
                    )
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or (_is_dunder(node.id) and node.id != "__name__"):
                problems.append(f"line {lineno}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if id(node) in bare_eval:
                continue
            if _refused_name(attr):
                problems.append(
                    f"line {lineno}: use of '.{attr}' is not allowed (file or system access)"
                )
            elif _is_dunder(attr) and attr not in ALLOWED_DUNDER_ATTRIBUTES:
                problems.append(f"line {lineno}: use of '.{attr}' is not allowed")
            elif _other_refusal(attr):
                problems.append(
                    f"line {lineno}: use of '.{attr}' is not allowed ({_other_refusal(attr)})"
                )
            elif _is_private(attr) and not (
                isinstance(node.value, ast.Name) and node.value.id in OWN_OBJECTS
            ):
                problems.append(
                    f"line {lineno}: use of '.{attr}' is not allowed (a name that begins with "
                    "an underscore may only be used on self)"
                )
        elif isinstance(node, ast.keyword):
            if node.arg in BANNED_KEYWORDS:
                problems.append(
                    f"line {getattr(node.value, 'lineno', 0)}: the argument '{node.arg}' is "
                    "not allowed (worker processes cannot be started from strategy code)"
                )
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {lineno}: global and nonlocal statements are not allowed")

    names = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if "build_features" not in names:
        problems.append("the file must define a top-level function build_features(prices)")
    problems += _date_problems(tree)
    # De-duplicate while keeping order.
    return list(dict.fromkeys(problems))


def check_source(source: str) -> None:
    """Raise :class:`StrategyError` if the source is rejected."""
    problems = find_problems(source)
    if problems:
        shown = problems[:10]
        more = f"\n(and {len(problems) - 10} more)" if len(problems) > 10 else ""
        raise StrategyError("Strategy code rejected:\n- " + "\n- ".join(shown) + more)
