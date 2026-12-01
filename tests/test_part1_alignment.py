"""Part 1: alignment reading and site pattern compression."""

from pathlib import Path

import numpy as np
import pytest

from mptree.alignment import Alignment, compress_patterns, read_alignment, read_fasta

DATA = Path(__file__).resolve().parent.parent / "data"


def test_read_fasta():
    aln = read_fasta(DATA / "examples" / "four_taxa.fasta")
    assert aln.names == ["A", "B", "C", "D"]
    assert aln.seqs == ["ACG", "ATG", "GCT", "GTT"]


def test_phylip_sequential_and_interleaved_agree():
    seq = read_alignment(DATA / "examples" / "five_taxa.phy")
    inter = read_alignment(DATA / "examples" / "five_taxa_interleaved.phy")
    assert seq.names == ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    assert seq.n_sites == 12
    assert seq.names == inter.names and seq.seqs == inter.seqs


def test_unequal_lengths_rejected():
    with pytest.raises(ValueError):
        Alignment(["a", "b"], ["ACG", "AC"])


def test_pattern_compression_weights():
    # columns: 0 = 2 = 4 (AAC), 1 = 3 (CCG), 5 is unique
    aln = Alignment(["x", "y", "z"], ["ACACAT", "ACACAT", "CGCGCA"])
    data = compress_patterns(aln)
    assert data.n_patterns == 3
    assert list(data.weights) == [3, 2, 1]
    assert data.weights.sum() == aln.n_sites
    assert list(data.site_to_pattern) == [0, 1, 0, 1, 0, 2]


def test_pattern_compression_reconstructs_alignment():
    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list("ACGT"), size=200)) for _ in range(6)]
    aln = Alignment([f"t{i}" for i in range(6)], seqs)
    data = compress_patterns(aln)
    states = np.array(list(data.states))
    for t, seq in enumerate(seqs):
        rebuilt = "".join(states[data.leaf_sets[t, data.site_to_pattern].argmax(axis=1)])
        assert rebuilt == seq


def test_ambiguity_and_gaps():
    aln = Alignment(["x", "y", "z"], ["R", "-", "A"])
    data = compress_patterns(aln, "ACGT")
    assert list(data.leaf_sets[0, 0]) == [True, False, True, False]  # R = A/G
    assert data.leaf_sets[1, 0].all()                                 # gap = any
    assert list(data.leaf_sets[2, 0]) == [True, False, False, False]


def test_unknown_character_rejected():
    with pytest.raises(ValueError):
        compress_patterns(Alignment(["x", "y", "z"], ["A", "C", "Z"]))
