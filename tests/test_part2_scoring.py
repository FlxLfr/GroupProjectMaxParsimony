"""Part 2: Sankoff and Fitch, checked by hand on four taxa and three sites.

Alignment (data/examples/four_taxa.fasta):

        site 1  2  3
    A        A  C  G
    B        A  T  G
    C        G  C  T
    D        G  T  T

Unit costs, counted by hand:

    tree          site 1  site 2  site 3  total
    ((A,B),(C,D))    1       2       1       4
    ((A,C),(B,D))    2       1       2       5
    ((A,D),(B,C))    2       2       2       6

Transition/transversion costs (A<->G and C<->T cost 1, everything else 2),
tree ((A,B),(C,D)): site 1 one A<->G = 1, site 2 two C<->T = 2,
site 3 one G<->T = 2, total 5.
"""

import random
from pathlib import Path

import numpy as np
import pytest

from mptree.alignment import Alignment, compress_patterns, read_alignment
from mptree.costmatrix import read_cost_matrix, unit_costs
from mptree.scoring import (fitch_score, fitch_site_scores, sankoff_score,
                            sankoff_site_scores)
from mptree.tree import Tree, random_tree

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def four():
    aln = read_alignment(DATA / "examples" / "four_taxa.fasta")
    return aln, compress_patterns(aln)


@pytest.mark.parametrize("newick, per_site, total", [
    ("((A,B),(C,D));", [1, 2, 1], 4),
    ("((A,C),(B,D));", [2, 1, 2], 5),
    ("((A,D),(B,C));", [2, 2, 2], 6),
])
def test_hand_example_unit_costs(four, newick, per_site, total):
    aln, data = four
    tree = Tree.from_newick(newick, aln.names)
    assert list(sankoff_site_scores(tree, data, unit_costs())) == per_site
    assert list(fitch_site_scores(tree, data)) == per_site
    assert sankoff_score(tree, data, unit_costs()) == total
    assert fitch_score(tree, data) == total


def test_hand_example_transition_transversion(four):
    aln, data = four
    cost = read_cost_matrix(DATA / "costs" / "ts_tv.txt")
    tree = Tree.from_newick("((A,B),(C,D));", aln.names)
    assert list(sankoff_site_scores(tree, data, cost)) == [1, 2, 2]
    assert sankoff_score(tree, data, cost) == 5


def test_unit_cost_file_matches_builtin(four):
    _, data = four
    assert read_cost_matrix(DATA / "costs" / "unit_dna.txt").is_unit


def test_weights_are_used():
    # the same column three times must cost three times as much
    aln = Alignment(["A", "B", "C", "D"], ["AAA", "AAA", "GGG", "GGG"])
    data = compress_patterns(aln)
    assert data.n_patterns == 1 and data.weights[0] == 3
    tree = Tree.from_newick("((A,B),(C,D));", aln.names)
    assert sankoff_score(tree, data, unit_costs()) == 3
    assert fitch_score(tree, data) == 3


def test_score_does_not_depend_on_root(four):
    aln, data = four
    from mptree.scoring import sankoff_vectors
    tree = Tree.from_newick("((A,C),(B,D));", aln.names)
    cost = read_cost_matrix(DATA / "costs" / "ts_tv.txt")
    scores = {float(data.weights @ sankoff_vectors(tree, data, cost, root=v).min(axis=1))
              for v in range(tree.n_nodes)}
    assert len(scores) == 1


def test_fitch_equals_sankoff_on_random_data():
    rng = random.Random(7)
    nprng = np.random.default_rng(7)
    for n_taxa in (4, 6, 10, 25):
        names = [f"t{i}" for i in range(n_taxa)]
        seqs = ["".join(nprng.choice(list("ACGT-R"), size=80)) for _ in names]
        data = compress_patterns(Alignment(names, seqs))
        for _ in range(5):
            tree = random_tree(names, rng)
            assert sankoff_score(tree, data, unit_costs()) == fitch_score(tree, data)


def test_states_must_match():
    aln = Alignment(["A", "B", "C"], ["A", "C", "G"])
    data = compress_patterns(aln, "ACGT")
    tree = Tree.from_newick("(A,B,C);", aln.names)
    with pytest.raises(ValueError):
        sankoff_score(tree, data, unit_costs("ACG"))
