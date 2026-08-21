"""alphakit — the evaluation harness for the Alpha Challenge.

Candidates implement `Submission(Strategy)` in submission/strategy.py. Everything
else here is the environment your strategy runs inside, and it is identical to
the one we score you in.
"""
from .bundle import Bundle
from .constraints import Constraints
from .context import Context, LookaheadError
from .costs import CostModel
from .engine import Result, run
from .report import Gates, render
from .strategy import Strategy

__version__ = "1.0.0"

__all__ = [
    "Bundle",
    "Constraints",
    "Context",
    "CostModel",
    "Gates",
    "LookaheadError",
    "Result",
    "Strategy",
    "render",
    "run",
]
