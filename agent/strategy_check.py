"""Static check of strategy code before it is run.

Strategy files are written by the LLM. This check rejects code that tries to
read or write files, reach the network, start processes, or import anything
outside a small list of numeric libraries.

It is a guardrail, not a security boundary. A denylist over Python's AST can
be outwitted by determined code. The runner adds two more layers (restricted
builtins and a runtime audit hook), and the strategy process is only ever
handed prices from before the test period. To run code you actively distrust,
put the whole agent in a container.
"""

from __future__ import annotations

import ast

MAX_SOURCE_BYTES = 100_000

# Top-level packages strategy code may import.
ALLOWED_IMPORTS = frozenset(
    {
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "math",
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
        "dump",
        "dumps",
        "save_model",
        "model_to_string",
        "HDFStore",
        "ExcelWriter",
        "ExcelFile",
    }
)

# The only dunder attribute strategy code needs (for ``super().__init__()``).
ALLOWED_DUNDER_ATTRIBUTES = frozenset({"__init__"})


class StrategyError(Exception):
    """Strategy code was rejected. The message is shown to the LLM."""


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _check_module_path(dotted: str, lineno: int, problems: list[str]) -> None:
    parts = dotted.split(".")
    if parts[0] not in ALLOWED_IMPORTS:
        problems.append(
            f"line {lineno}: import of '{dotted}' is not allowed "
            f"(allowed: {', '.join(sorted(ALLOWED_IMPORTS - {'__future__'}))})"
        )
        return
    banned = [part for part in parts[1:] if part in BANNED_MODULE_PARTS]
    if banned:
        problems.append(f"line {lineno}: import of '{dotted}' is not allowed ('{banned[0]}')")


def find_problems(source: str) -> list[str]:
    """Return the reasons this source is rejected. Empty means it passed."""
    if len(source.encode("utf-8", errors="replace")) > MAX_SOURCE_BYTES:
        return [f"strategy file is larger than {MAX_SOURCE_BYTES} bytes"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]

    problems: list[str] = []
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
                elif alias.name in BANNED_ATTRIBUTES or _is_dunder(alias.name):
                    problems.append(
                        f"line {lineno}: importing '{alias.name}' from '{module}' is not allowed"
                    )
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or (_is_dunder(node.id) and node.id != "__name__"):
                problems.append(f"line {lineno}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in BANNED_ATTRIBUTES or attr.startswith("read_"):
                problems.append(
                    f"line {lineno}: use of '.{attr}' is not allowed (file or system access)"
                )
            elif _is_dunder(attr) and attr not in ALLOWED_DUNDER_ATTRIBUTES:
                problems.append(f"line {lineno}: use of '.{attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {lineno}: global and nonlocal statements are not allowed")

    names = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if "build_features" not in names:
        problems.append("the file must define a top-level function build_features(prices)")
    # De-duplicate while keeping order.
    return list(dict.fromkeys(problems))


def check_source(source: str) -> None:
    """Raise :class:`StrategyError` if the source is rejected."""
    problems = find_problems(source)
    if problems:
        shown = problems[:10]
        more = f"\n(and {len(problems) - 10} more)" if len(problems) > 10 else ""
        raise StrategyError("Strategy code rejected:\n- " + "\n- ".join(shown) + more)
