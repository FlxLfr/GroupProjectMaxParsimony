"""Cost matrix over the character states (input of Sankoff's algorithm).

File format (whitespace separated, ``#`` starts a comment)::

    # transitions cost 1, transversions cost 2
       A  C  G  T
    A  0  2  1  2
    C  2  0  2  1
    G  1  2  0  2
    T  2  1  2  0

The first non-comment line lists the states, every further line is
``state c_1 ... c_k`` = cost of changing from that state into state j.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CostMatrix:
    states: str          # e.g. "ACGT"; one character per state
    costs: np.ndarray    # float, shape (k, k); costs[i, j] = cost of i -> j

    def __post_init__(self) -> None:
        k = len(self.states)
        self.costs = np.asarray(self.costs, dtype=float)
        if self.costs.shape != (k, k):
            raise ValueError(f"cost matrix must be {k}x{k}, got {self.costs.shape}")
        if len(set(self.states)) != k:
            raise ValueError("states in the cost matrix must be distinct")
        if (self.costs < 0).any():
            raise ValueError("costs must be non-negative")
        if (np.diag(self.costs) != 0).any():
            raise ValueError("the diagonal (no change) must have cost 0")

    @property
    def is_unit(self) -> bool:
        """True if every change costs 1 (then Fitch gives the same score)."""
        k = len(self.states)
        return bool(np.array_equal(self.costs, 1.0 - np.eye(k)))


def unit_costs(states: str = "ACGT") -> CostMatrix:
    k = len(states)
    return CostMatrix(states, 1.0 - np.eye(k))


def read_cost_matrix(path: str | Path) -> CostMatrix:
    rows: list[list[str]] = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                rows.append(line.split())
    if not rows:
        raise ValueError(f"{path}: empty cost matrix file")

    header = [s.upper() for s in rows[0]]
    if any(len(s) != 1 for s in header):
        raise ValueError("each state must be a single character")
    states = "".join(header)
    if len(rows) - 1 != len(states):
        raise ValueError(f"expected {len(states)} matrix rows, got {len(rows) - 1}")

    costs = np.zeros((len(states), len(states)))
    for row in rows[1:]:
        state = row[0].upper()
        if state not in states:
            raise ValueError(f"row label {state!r} is not in the header")
        if len(row) - 1 != len(states):
            raise ValueError(f"row {state!r} must have {len(states)} costs")
        costs[states.index(state)] = [float(x) for x in row[1:]]
    return CostMatrix(states, costs)
