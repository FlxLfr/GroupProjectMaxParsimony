"""Part 2: the parsimony score of a fixed tree (Sankoff, and Fitch as a check).

Sankoff (weighted parsimony)
----------------------------
For every node v and state i, S_v(i) = minimum cost of the subtree below v
given that v has state i.

* leaf:      S_v(i) = 0 if the leaf allows state i, else infinity
* internal:  S_v(i) = sum over children c of  min_j ( cost[i, j] + S_c(j) )

The score of a site is min_i S_root(i), and the score of the tree is the
weighted sum over the site patterns. The tree is unrooted, so we pick an
internal node as "root"; the result does not depend on that choice as long as
the cost matrix is symmetric.

All patterns are handled at once with NumPy: S_v is an array of shape
(n_patterns, n_states), and the step to the parent costs
O(n_patterns * n_states^2).

Fitch (unit costs)
------------------
Each node keeps a set of states (a bit mask). For two children with sets a
and b: if a & b is non-empty the parent gets a & b, otherwise a | b and the
score grows by one. For unit costs this gives the same score as Sankoff,
which is what the tests check.
"""

from __future__ import annotations

import numpy as np

from .alignment import PatternData
from .costmatrix import CostMatrix
from .tree import Tree


# ---------------------------------------------------------------------------
# Sankoff
# ---------------------------------------------------------------------------

def leaf_cost_vectors(data: PatternData) -> np.ndarray:
    """S for every leaf: shape (n_taxa, n_patterns, n_states), 0 or inf."""
    return np.where(data.leaf_sets, 0.0, np.inf)


def _check_states(data: PatternData, cost: CostMatrix) -> None:
    if data.states != cost.states:
        raise ValueError(f"alignment states {data.states!r} and cost matrix "
                         f"states {cost.states!r} differ")


def transfer(child: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """What a child with cost vectors ``child`` adds to its parent.

    result[p, i] = min_j ( cost[i, j] + child[p, j] )
    """
    # shapes: child[:, None, :] -> (P, 1, k), cost[None] -> (1, k, k)
    return (child[:, None, :] + cost[None, :, :]).min(axis=2)


def sankoff_vectors(tree: Tree, data: PatternData, cost: CostMatrix,
                    root: int | None = None) -> np.ndarray:
    """S_root, shape (n_patterns, n_states), computed from the leaves up."""
    _check_states(data, cost)
    if root is None:
        root = tree.adj[0][0]  # the internal node next to leaf 0
    leaves = leaf_cost_vectors(data)
    S: dict[int, np.ndarray] = {}
    for v, parent in tree.postorder(root):
        # a leaf contributes its own 0/inf vector; this also makes it possible
        # to use a leaf as the root (then it has one child)
        vec = leaves[v] if tree.is_leaf(v) else np.zeros_like(leaves[0])
        for c in tree.children(v, parent):
            vec = vec + transfer(S.pop(c), cost.costs)
        S[v] = vec
    return S[root]


def sankoff_site_scores(tree: Tree, data: PatternData, cost: CostMatrix) -> np.ndarray:
    """Minimum cost of each pattern (not yet multiplied by the weights)."""
    return sankoff_vectors(tree, data, cost).min(axis=1)


def sankoff_score(tree: Tree, data: PatternData, cost: CostMatrix) -> float:
    """Parsimony score of the tree: weighted sum over the patterns."""
    return float(data.weights @ sankoff_site_scores(tree, data, cost))


# ---------------------------------------------------------------------------
# Fitch
# ---------------------------------------------------------------------------

def leaf_bitmasks(data: PatternData) -> np.ndarray:
    """Encode each leaf state set as an integer: bit s set <=> state s allowed."""
    if data.n_states > 63:
        raise ValueError("Fitch bit masks support at most 63 states")
    bits = (1 << np.arange(data.n_states)).astype(np.int64)
    return (data.leaf_sets * bits).sum(axis=2)  # shape (n_taxa, n_patterns)


def fitch_site_scores(tree: Tree, data: PatternData) -> np.ndarray:
    """Number of changes per pattern under unit costs."""
    leaves = leaf_bitmasks(data)
    changes = np.zeros(data.n_patterns, dtype=np.int64)
    root = tree.adj[0][0]
    sets: dict[int, np.ndarray] = {}
    for v, parent in tree.postorder(root):
        if tree.is_leaf(v):
            sets[v] = leaves[v]
            continue
        kids = tree.children(v, parent)
        acc = sets.pop(kids[0])
        # combine the children one after another (the root has three)
        for c in kids[1:]:
            other = sets.pop(c)
            inter = acc & other
            empty = inter == 0
            changes += empty
            acc = np.where(empty, acc | other, inter)
        sets[v] = acc
    return changes


def fitch_score(tree: Tree, data: PatternData) -> int:
    return int(data.weights @ fitch_site_scores(tree, data))
