"""Which models the trainer offers and which parameters each accepts.

Parameters are allowlisted: several libraries accept parameters that name
files to read or write, and those never need to be reachable from the LLM.
Shared by the parent process (to reject bad requests early) and the runner.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from .config import MODEL_CHOICES
from .strategy_check import OPTIONAL_IMPORTS, imported_packages

LIGHTGBM_OBJECTIVES = ("regression", "regression_l1", "huber", "fair")
MLP_ACTIVATIONS = ("relu", "tanh", "logistic")

# name -> allowed parameter names
ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "signal": frozenset({"weights", "zscore"}),
    "linear": frozenset({"fit_intercept", "positive"}),
    "ridge": frozenset({"alpha", "fit_intercept"}),
    "lasso": frozenset({"alpha", "fit_intercept", "max_iter"}),
    "elasticnet": frozenset({"alpha", "l1_ratio", "fit_intercept", "max_iter"}),
    "lightgbm": frozenset(
        {
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "max_depth",
            "min_child_samples",
            "min_child_weight",
            "min_split_gain",
            "subsample",
            "subsample_freq",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "max_bin",
            "objective",
        }
    ),
    "mlp": frozenset(
        {
            "hidden_layer_sizes",
            "alpha",
            "learning_rate_init",
            "max_iter",
            "activation",
            "batch_size",
            "early_stopping",
        }
    ),
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "signal": {"zscore": True},
    "linear": {},
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 1e-4, "max_iter": 5000},
    "elasticnet": {"alpha": 1e-4, "l1_ratio": 0.5, "max_iter": 5000},
    "lightgbm": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "mlp": {
        "hidden_layer_sizes": [32, 16],
        "alpha": 1e-3,
        "max_iter": 200,
        "early_stopping": True,
    },
}

# Keep models small: this is a research loop, not a compute contest.
MAX_TREES = 2000
MAX_LEAVES = 255
MAX_MLP_LAYERS = 3
MAX_MLP_WIDTH = 128
MAX_ITER = 10_000


def installed(package: str) -> bool:
    """Whether a package strategy code may import is installed here."""
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def missing_packages(source: str) -> dict[str, str]:
    """Optional packages a strategy file imports that are not installed, with how to get each."""
    wanted = imported_packages(source) & set(OPTIONAL_IMPORTS)
    return {name: OPTIONAL_IMPORTS[name] for name in sorted(wanted) if not installed(name)}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_params(model: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """Return the cleaned parameters, or raise ValueError with a message for the LLM."""
    if model not in MODEL_CHOICES:
        raise ValueError(f"unknown model {model!r}; choose one of {', '.join(MODEL_CHOICES)}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    params = dict(params)
    if model == "custom":
        # Passed as-is to the strategy file's build_model(params).
        return params

    allowed = ALLOWED_PARAMS[model]
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(
            f"model '{model}' does not accept {unknown}; allowed parameters: {sorted(allowed)}"
        )

    if model == "signal":
        weights = params.get("weights")
        if weights is not None:
            if not isinstance(weights, dict) or not weights:
                raise ValueError("weights must be an object mapping feature name to number")
            if not all(_is_number(v) for v in weights.values()):
                raise ValueError("every weight must be a number")
            if not any(v != 0 for v in weights.values()):
                raise ValueError("at least one weight must be non-zero")
        if "zscore" in params and not isinstance(params["zscore"], bool):
            raise ValueError("zscore must be true or false")
        return params

    for key, value in params.items():
        if key in ("fit_intercept", "positive", "early_stopping"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
        elif key == "objective":
            if value not in LIGHTGBM_OBJECTIVES:
                raise ValueError(f"objective must be one of {LIGHTGBM_OBJECTIVES}")
        elif key == "activation":
            if value not in MLP_ACTIVATIONS:
                raise ValueError(f"activation must be one of {MLP_ACTIVATIONS}")
        elif key == "hidden_layer_sizes":
            ok = (
                isinstance(value, list)
                and 1 <= len(value) <= MAX_MLP_LAYERS
                and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
                and all(1 <= v <= MAX_MLP_WIDTH for v in value)
            )
            if not ok:
                raise ValueError(
                    f"hidden_layer_sizes must be a list of 1 to {MAX_MLP_LAYERS} integers, "
                    f"each between 1 and {MAX_MLP_WIDTH}"
                )
        elif not _is_number(value):
            raise ValueError(f"{key} must be a number")
        elif value < 0 and key != "max_depth":
            raise ValueError(f"{key} must not be negative")

    if params.get("n_estimators", 1) > MAX_TREES or params.get("n_estimators", 1) < 1:
        raise ValueError(f"n_estimators must be between 1 and {MAX_TREES}")
    if not 2 <= params.get("num_leaves", 2) <= MAX_LEAVES:
        raise ValueError(f"num_leaves must be between 2 and {MAX_LEAVES}")
    if not 1 <= params.get("max_iter", 1) <= MAX_ITER:
        raise ValueError(f"max_iter must be between 1 and {MAX_ITER}")
    for key in (
        "n_estimators",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "max_bin",
        "subsample_freq",
        "max_iter",
        "batch_size",
    ):
        if key in params and not isinstance(params[key], int):
            raise ValueError(f"{key} must be an integer")
    for key in ("subsample", "colsample_bytree", "l1_ratio"):
        if key in params and not 0 < params[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if "learning_rate" in params and not 0 < params["learning_rate"] <= 1:
        raise ValueError("learning_rate must be in (0, 1]")
    return params


def with_defaults(model: str, params: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULT_PARAMS.get(model, {}), **params}
