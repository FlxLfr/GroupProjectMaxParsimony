"""Part 1: unrooted binary tree and Newick, tested on a five-taxon tree."""

import random

import pytest

from mptree.tree import Tree, random_tree

NAMES = ["A", "B", "C", "D", "E"]


def test_five_taxon_tree_structure():
    t = Tree.from_newick("((A,B),C,(D,E));", NAMES)
    assert t.n_leaves == 5
    assert len(t.edges()) == 2 * 5 - 3          # 7 edges
    assert len(t.internal_edges()) == 5 - 3     # 2 internal edges


def test_five_taxon_splits():
    t = Tree.from_newick("((A,B),C,(D,E));", NAMES)
    # sides not containing A (leaf 0): {C,D,E} for the split AB|CDE, {D,E} for ABC|DE
    assert t.splits() == {frozenset({2, 3, 4}), frozenset({3, 4})}


def test_newick_roundtrip():
    t = Tree.from_newick("((A,B),C,(D,E));", NAMES)
    t2 = Tree.from_newick(t.to_newick(), NAMES)
    assert t.same_topology(t2)


def test_rooted_newick_is_unrooted():
    unrooted = Tree.from_newick("((A,B),C,(D,E));", NAMES)
    rooted = Tree.from_newick("(((A,B),C),(D,E));", NAMES)
    rooted_elsewhere = Tree.from_newick("((A,B),(C,(D,E)));", NAMES)
    assert unrooted.same_topology(rooted)
    assert unrooted.same_topology(rooted_elsewhere)


def test_branch_lengths_labels_and_quotes_ignored():
    t = Tree.from_newick("(('A':0.1,B:2e-3)95:0.5,C:1,('D':1,'E':1)x:0.2);", NAMES)
    assert t.same_topology(Tree.from_newick("((A,B),C,(D,E));", NAMES))


def test_quoted_names_roundtrip():
    names = ["Homo sapiens", "Pan's", "C", "D"]
    t = Tree.from_newick("(('Homo sapiens','Pan''s'),C,D);", names)
    assert Tree.from_newick(t.to_newick(), names).same_topology(t)


def test_different_topologies_differ():
    a = Tree.from_newick("((A,B),C,(D,E));", NAMES)
    b = Tree.from_newick("((A,C),B,(D,E));", NAMES)
    assert not a.same_topology(b)


@pytest.mark.parametrize("bad", [
    "((A,B),(C,D),E,F);",       # wrong taxa / multifurcation
    "((A,B,C),D,E);",           # internal node with 3 children
    "((A,B),C,(D,E);",          # unbalanced
    "((A,B),C,(D,X));",         # unknown taxon
])
def test_bad_newick_rejected(bad):
    with pytest.raises(ValueError):
        Tree.from_newick(bad, NAMES)


def test_random_trees_are_valid():
    rng = random.Random(42)
    names = [f"t{i}" for i in range(30)]
    for _ in range(20):
        t = random_tree(names, rng)
        t.validate()
        assert len(t.splits()) == len(names) - 3
        assert Tree.from_newick(t.to_newick(), names).same_topology(t)


def test_deep_caterpillar_tree():
    # 500 taxa in a chain: must not hit the recursion limit when parsing/traversing
    names = [f"t{i}" for i in range(500)]
    newick = names[0]
    for name in names[1:-1]:
        newick = f"({newick},{name})"
    newick = f"({newick},{names[-1]});"
    t = Tree.from_newick(newick, names)
    assert len(t.splits()) == 497
    assert Tree.from_newick(t.to_newick(), names).same_topology(t)
