"""Autonomous quant research agent (milestone 2).

The LLM is the outer-loop researcher: it proposes features and small models,
the harness in this package trains and scores them, and every result is
recorded by the harness rather than by the LLM. See ``agent/README.md``.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
