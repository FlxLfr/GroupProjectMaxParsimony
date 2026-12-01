"""Part 1b: unrooted binary trees, Newick reader and writer.

Representation
--------------
Nodes are integers.

* Leaves are ``0 .. n-1``; leaf ``i`` is the taxon ``names[i]``, so a leaf id
  is also the row of that taxon in the pattern data.
* Internal nodes are ``n .. 2n-3``. A complete unrooted binary tree with
  n leaves has n-2 internal nodes and 2n-3 edges.
* ``adj[v]`` is the list of neighbours of v: 1 for a leaf, 3 for an internal
  node. An edge is a pair of neighbouring nodes.

The tree has no root. Algorithms that need one (Sankoff, Fitch, the Newick
writer) pick a node and walk away from it, see :meth:`Tree.postorder`.
"""

from __future__ import annotations

import random
from typing import Iterator, Sequence

Edge = tuple[int, int]


class Tree:
    def __init__(self, names: Sequence[str], adj: list[list[int]] | None = None):
        if len(names) < 3:
            raise ValueError("an unrooted binary tree needs at least 3 taxa")
        self.names = list(names)
        self.n_leaves = len(names)
        self.adj: list[list[int]] = adj if adj is not None else [
            [] for _ in range(2 * self.n_leaves - 2)
        ]

    # ------------------------------------------------------------------ basics
    @property
    def n_nodes(self) -> int:
        return 2 * self.n_leaves - 2

    def is_leaf(self, v: int) -> bool:
        return v < self.n_leaves

    def edges(self) -> list[Edge]:
        """All edges, each once, as (smaller id, larger id)."""
        return [(u, v) for u in range(len(self.adj)) for v in self.adj[u] if u < v]

    def internal_edges(self) -> list[Edge]:
        """Edges between two internal nodes (the ones where NNIs happen)."""
        return [(u, v) for u, v in self.edges()
                if not self.is_leaf(u) and not self.is_leaf(v)]

    def copy(self) -> "Tree":
        return Tree(self.names, [list(nb) for nb in self.adj])

    def validate(self) -> None:
        """Raise ValueError unless this is a complete unrooted binary tree."""
        n = self.n_leaves
        if len(self.adj) != 2 * n - 2:
            raise ValueError("wrong number of nodes")
        for v, nb in enumerate(self.adj):
            want = 1 if self.is_leaf(v) else 3
            if len(nb) != want:
                raise ValueError(f"node {v} has degree {len(nb)}, expected {want}")
            for u in nb:
                if v not in self.adj[u]:
                    raise ValueError(f"edge {v}-{u} is not symmetric")
        if len(self.edges()) != 2 * n - 3:
            raise ValueError("wrong number of edges")
        if len(self.postorder(0)) != self.n_nodes:  # connected (+ #edges => no cycle)
            raise ValueError("tree is not connected")

    # --------------------------------------------------------------- traversal
    def postorder(self, root: int) -> list[tuple[int, int]]:
        """(node, parent) pairs, every child before its parent; root last with parent -1.

        Iterative, so deep (caterpillar) trees do not hit Python's recursion limit.
        """
        order: list[tuple[int, int]] = []
        stack = [(root, -1, False)]
        while stack:
            v, parent, children_done = stack.pop()
            if children_done:
                order.append((v, parent))
                continue
            stack.append((v, parent, True))
            for u in self.adj[v]:
                if u != parent:
                    stack.append((u, v, False))
        return order

    def children(self, v: int, parent: int) -> list[int]:
        return [u for u in self.adj[v] if u != parent]

    # ---------------------------------------------------- building / changing
    def _connect(self, u: int, v: int) -> None:
        self.adj[u].append(v)
        self.adj[v].append(u)

    def _disconnect(self, u: int, v: int) -> None:
        self.adj[u].remove(v)
        self.adj[v].remove(u)

    def insert_leaf(self, leaf: int, edge: Edge, new_internal: int) -> None:
        """Subdivide ``edge`` by the new internal node and hang ``leaf`` on it.

        Used by stepwise addition (part 3) and by :func:`random_tree`.
        """
        u, v = edge
        self._disconnect(u, v)
        self._connect(u, new_internal)
        self._connect(new_internal, v)
        self._connect(new_internal, leaf)

    # ------------------------------------------------------------------ splits
    def splits(self) -> set[frozenset[int]]:
        """The non-trivial bipartitions, each given by the side WITHOUT leaf 0.

        Two trees on the same taxa have the same topology iff their split sets
        are equal; the Robinson-Foulds distance is the size of the symmetric
        difference of the two sets.
        """
        below: dict[int, frozenset[int]] = {}
        result: set[frozenset[int]] = set()
        for v, parent in self.postorder(0):
            if self.is_leaf(v) and v != 0:
                below[v] = frozenset([v])
                continue
            below[v] = frozenset().union(*(below[c] for c in self.children(v, parent)))
            if parent != -1 and 1 < len(below[v]) < self.n_leaves - 1:
                result.add(below[v])
        return result

    def same_topology(self, other: "Tree") -> bool:
        return self.names == other.names and self.splits() == other.splits()

    # ------------------------------------------------------------------ newick
    def to_newick(self) -> str:
        """Newick string, written from the internal node next to leaf 0."""
        start = self.adj[0][0]
        text: dict[int, str] = {}
        for v, parent in self.postorder(start):  # iterative, no recursion limit
            if self.is_leaf(v):
                text[v] = _quote(self.names[v])
            else:
                kids = self.children(v, parent)
                text[v] = "(" + ",".join(text.pop(c) for c in kids) + ")"
        return text[start] + ";"

    @classmethod
    def from_newick(cls, text: str, names: Sequence[str] | None = None) -> "Tree":
        """Parse a binary Newick tree (rooted or unrooted).

        ``names`` fixes the leaf numbering (use the alignment's taxon order);
        if omitted, leaves are numbered in the order they appear.
        Branch lengths and internal node labels are read and ignored.
        A rooted tree (root with two children) is unrooted by removing the root.
        """
        children, labels = _parse_newick(text)
        leaf_nodes = [i for i in range(len(children)) if not children[i]]
        leaf_names = [labels[i] for i in leaf_nodes]
        if any(not name for name in leaf_names):
            raise ValueError("every leaf in the Newick tree needs a name")
        if names is None:
            names = leaf_names
        if sorted(leaf_names) != sorted(names):
            missing = set(names) - set(leaf_names)
            extra = set(leaf_names) - set(names)
            raise ValueError(f"Newick taxa differ from alignment: "
                             f"missing {sorted(missing)}, unknown {sorted(extra)}")
        tree = cls(names)

        # map parse-node index -> tree node id
        node_id: dict[int, int] = {}
        for i in leaf_nodes:
            node_id[i] = tree.names.index(labels[i])
        next_internal = tree.n_leaves
        root = 0  # _parse_newick puts the root first
        for i in range(len(children)):
            if children[i] and not (i == root and len(children[i]) == 2):
                node_id[i] = next_internal
                next_internal += 1

        for i, kids in enumerate(children):
            if not kids:
                continue
            if i == root and len(kids) == 2:
                # rooted tree: drop the root, join its two children directly
                tree._connect(node_id[kids[0]], node_id[kids[1]])
                continue
            want = 3 if i == root else 2
            if len(kids) != want:
                raise ValueError("tree is not binary (a node has "
                                 f"{len(kids)} children)")
            for k in kids:
                tree._connect(node_id[i], node_id[k])

        tree.validate()
        return tree


# ---------------------------------------------------------------------- helpers

def random_tree(names: Sequence[str], rng: random.Random | None = None) -> Tree:
    """A random unrooted binary tree: add the leaves one by one on random edges."""
    rng = rng or random.Random()
    tree = Tree(names)
    n = tree.n_leaves
    order = list(range(n))
    rng.shuffle(order)
    # start: three leaves around the first internal node
    centre = n
    for leaf in order[:3]:
        tree._connect(centre, leaf)
    next_internal = n + 1
    for leaf in order[3:]:
        tree.insert_leaf(leaf, rng.choice(tree.edges()), next_internal)
        next_internal += 1
    return tree


def iter_newick_tokens(text: str) -> Iterator[str]:
    """Split a Newick string into ( ) , : ; and labels (quotes are kept)."""
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "(),:;":
            yield ch
            i += 1
        elif ch == "[":  # comment
            i = text.index("]", i) + 1
        elif ch == "'":
            j = i + 1
            while True:
                j = text.index("'", j)
                if j + 1 < len(text) and text[j + 1] == "'":  # '' = escaped quote
                    j += 2
                else:
                    break
            yield text[i:j + 1]
            i = j + 1
        else:
            j = i
            while j < len(text) and text[j] not in "(),:;[" and not text[j].isspace():
                j += 1
            yield text[i:j]
            i = j


def _parse_newick(text: str) -> tuple[list[list[int]], list[str]]:
    """Generic rooted parse: children lists and labels; node 0 is the root.

    ``current`` is the node that the next '(' / label / branch length belongs
    to; ``open_nodes`` are the internal nodes whose ')' has not been seen yet.
    """
    children: list[list[int]] = [[]]
    labels: list[str] = [""]
    current = 0
    open_nodes: list[int] = []
    expect_length = False
    finished = False
    for tok in iter_newick_tokens(text):
        if finished:
            raise ValueError("text after ';' in Newick string")
        if tok == "(":
            open_nodes.append(current)
            current = _new_child(children, labels, current)
        elif tok == ",":
            if not open_nodes:
                raise ValueError("',' outside of parentheses")
            current = _new_child(children, labels, open_nodes[-1])
        elif tok == ")":
            if not open_nodes:
                raise ValueError("unbalanced ')'")
            current = open_nodes.pop()
        elif tok == ":":
            expect_length = True
        elif tok == ";":
            finished = True
        elif expect_length:
            float(tok)  # check that it is a number, then ignore it
            expect_length = False
        else:
            labels[current] = _unquote(tok)
    if open_nodes:
        raise ValueError("unbalanced parentheses in Newick string")
    for i in range(len(children)):
        if not children[i] and not labels[i]:
            raise ValueError("empty leaf in Newick string")
    return children, labels


def _new_child(children: list[list[int]], labels: list[str], parent: int) -> int:
    new = len(children)
    children.append([])
    labels.append("")
    children[parent].append(new)
    return new


def _quote(name: str) -> str:
    if any(c in name for c in "(),:;[]' \t"):
        return "'" + name.replace("'", "''") + "'"
    return name


def _unquote(tok: str) -> str:
    if tok.startswith("'") and tok.endswith("'"):
        return tok[1:-1].replace("''", "'")
    return tok
