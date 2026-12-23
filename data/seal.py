"""The seal on the test period.

Everything dated on or after ``TEST_START`` is the final exam. It is stored in
its own file and is only read when the human owner has unsealed it by setting
an environment variable for that one run. The loader and the referee both go
through ``require_unsealed``, so there is a single gate, and it sits in front
of the one function that opens the sealed file (``store.read_sealed_prices``).

This is a speed bump and an audit trail, not a lock: anything that can set
environment variables, read the parquet file directly, or download prices
itself can get around it.

A second, narrower door
-----------------------
A model that is followed day by day (``agent/predict.py``) has to see the
latest prices to say what it would hold tomorrow, and the latest prices lie
in the test period. For that one use the sealed files can be read without
unsealing, through ``store.read_sealed_inputs``: as inputs to a prediction,
never as outcomes to score one against. Every such read is written to the
same access log, with ``PREDICTION_INPUTS`` as its purpose. Scoring anything
on the test period still goes through ``require_unsealed``: the referee has
no other way in.
"""

from __future__ import annotations

import os

import pandas as pd

TEST_START = pd.Timestamp("2024-01-01")

UNSEAL_ENV_VAR = "QUANT_UNSEAL_TEST"
_UNSEAL_VALUE = "1"

# What the access log says when a sealed file was read to make a prediction
# from, with the test period still sealed (see ``store.read_sealed_inputs``).
PREDICTION_INPUTS = "inputs for daily predictions; nothing is scored"


class SealedTestError(PermissionError):
    """Raised when sealed test-period data is requested without unsealing."""


def is_unsealed() -> bool:
    return os.environ.get(UNSEAL_ENV_VAR, "") == _UNSEAL_VALUE


def require_unsealed(action: str) -> None:
    """Raise ``SealedTestError`` unless the test period has been unsealed.

    The message deliberately does not say how to unseal: an automated agent
    reads this message, and the decision to open the test set belongs to the
    human owner.
    """
    if not is_unsealed():
        raise SealedTestError(
            f"Refusing to {action}: data from {TEST_START.date()} onward is the sealed "
            "test period. Use the train and validation periods for research. Only the "
            "human owner of the project may unseal the test period."
        )
