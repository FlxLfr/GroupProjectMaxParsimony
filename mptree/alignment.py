"""Part 1a: read a multiple alignment and compress it into weighted site patterns.

Supported input formats
-----------------------
* aligned FASTA  (``>name`` lines followed by sequence lines)
* relaxed PHYLIP (header ``ntax nchar``, then ``name sequence`` lines;
  sequential with one line per taxon, or interleaved in blocks)

Site pattern compression
------------------------
Two alignment columns that are identical give the same parsimony cost on every
tree. We therefore keep each distinct column once (a *pattern*) together with
a *weight* = how often it occurs. The parsimony score of a tree is then
``sum(weight[p] * cost[p])`` over the patterns p.

Each character of a pattern is stored as the *set of states it allows*
(a boolean vector over the states). ``A`` allows only A; the IUPAC code ``R``
allows A and G; gaps and missing data (``-``, ``?``, ``N``) allow every state.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# IUPAC nucleotide codes -> set of bases. U is read as T.
DNA_STATES = "ACGT"
IUPAC_DNA = {
    "A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG",
    "N": "ACGT", "X": "ACGT",
}
# Characters that mean "unknown / any state" for every alphabet.
MISSING = set("-?.")


@dataclass
class Alignment:
    """A multiple alignment: taxon names and their (equally long) sequences."""

    names: list[str]
    seqs: list[str]

    def __post_init__(self) -> None:
        if len(self.names) != len(self.seqs):
            raise ValueError("number of names and sequences differ")
        if len(set(self.names)) != len(self.names):
            dup = sorted({n for n in self.names if self.names.count(n) > 1})
            raise ValueError(f"duplicate taxon names: {dup}")
        lengths = {len(s) for s in self.seqs}
        if len(lengths) > 1:
            raise ValueError(f"sequences have different lengths: {sorted(lengths)}")
        self.seqs = [s.upper() for s in self.seqs]

    @property
    def n_taxa(self) -> int:
        return len(self.names)

    @property
    def n_sites(self) -> int:
        return len(self.seqs[0]) if self.seqs else 0


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

def read_fasta(path: str | Path) -> Alignment:
    names: list[str] = []
    chunks: list[list[str]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith(">"):
                # the name is the first word after '>'
                header = line[1:].strip()
                if not header:
                    raise ValueError("FASTA record without a name")
                names.append(header.split()[0])
                chunks.append([])
            else:
                if not chunks:
                    raise ValueError("FASTA file does not start with '>'")
                chunks[-1].append("".join(line.split()))
    return Alignment(names, ["".join(c) for c in chunks])


def read_phylip(path: str | Path) -> Alignment:
    """Relaxed PHYLIP: names are separated from the sequence by whitespace.

    Handles sequential files (one line per taxon) and interleaved files
    (first block: ``name seq``; following blocks: ``seq`` only, same taxon order).
    """
    with open(path) as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    if not lines:
        raise ValueError("empty PHYLIP file")
    try:
        n_taxa, n_sites = (int(x) for x in lines[0].split()[:2])
    except ValueError:
        raise ValueError("PHYLIP header must be 'ntax nchar'") from None

    body = lines[1:]
    if len(body) < n_taxa:
        raise ValueError(f"PHYLIP header says {n_taxa} taxa, found {len(body)} lines")

    names: list[str] = []
    parts: list[list[str]] = []
    for line in body[:n_taxa]:
        fields = line.split(maxsplit=1)
        names.append(fields[0])
        parts.append(["".join(fields[1].split())] if len(fields) > 1 else [])

    # interleaved: remaining lines belong to taxa 0,1,...,n-1,0,1,...
    for i, line in enumerate(body[n_taxa:]):
        parts[i % n_taxa].append("".join(line.split()))

    seqs = ["".join(p) for p in parts]
    aln = Alignment(names, seqs)
    if aln.n_sites != n_sites:
        raise ValueError(f"PHYLIP header says {n_sites} sites, found {aln.n_sites}")
    return aln


def read_alignment(path: str | Path) -> Alignment:
    """Read FASTA or PHYLIP, guessing the format from the first character."""
    with open(path) as fh:
        for line in fh:
            if line.strip():
                first = line.lstrip()[0]
                break
        else:
            raise ValueError(f"{path}: file is empty")
    return read_fasta(path) if first == ">" else read_phylip(path)


# --------------------------------------------------------------------------
# Site patterns
# --------------------------------------------------------------------------

@dataclass
class PatternData:
    """The compressed alignment that all scoring functions work on.

    leaf_sets[t, p, s] is True if taxon t may have state s at pattern p.
    """

    names: list[str]
    states: str
    leaf_sets: np.ndarray        # bool, shape (n_taxa, n_patterns, n_states)
    weights: np.ndarray          # int,  shape (n_patterns,)
    site_to_pattern: np.ndarray  # int,  shape (n_sites,)

    @property
    def n_taxa(self) -> int:
        return self.leaf_sets.shape[0]

    @property
    def n_patterns(self) -> int:
        return self.leaf_sets.shape[1]

    @property
    def n_states(self) -> int:
        return self.leaf_sets.shape[2]


def char_to_states(ch: str, states: str) -> str:
    """Which of ``states`` the alignment character ``ch`` allows."""
    if ch in MISSING:
        return states
    if ch in states:
        return ch
    if states == DNA_STATES and ch in IUPAC_DNA:
        return IUPAC_DNA[ch]
    raise ValueError(f"character {ch!r} is not one of the states {states!r}")


def compress_patterns(aln: Alignment, states: str = DNA_STATES) -> PatternData:
    """Collapse identical alignment columns into weighted patterns."""
    states = states.upper()
    pattern_index: dict[str, int] = {}
    columns: list[str] = []
    weights: list[int] = []
    site_to_pattern = np.empty(aln.n_sites, dtype=np.int64)

    for site in range(aln.n_sites):
        column = "".join(seq[site] for seq in aln.seqs)
        p = pattern_index.get(column)
        if p is None:
            p = len(columns)
            pattern_index[column] = p
            columns.append(column)
            weights.append(0)
        weights[p] += 1
        site_to_pattern[site] = p

    # translate every distinct character once
    lookup: dict[str, np.ndarray] = {}
    leaf_sets = np.zeros((aln.n_taxa, len(columns), len(states)), dtype=bool)
    for p, column in enumerate(columns):
        for t, ch in enumerate(column):
            mask = lookup.get(ch)
            if mask is None:
                allowed = char_to_states(ch, states)
                mask = np.array([s in allowed for s in states])
                lookup[ch] = mask
            leaf_sets[t, p] = mask

    return PatternData(
        names=list(aln.names),
        states=states,
        leaf_sets=leaf_sets,
        weights=np.array(weights, dtype=np.int64),
        site_to_pattern=site_to_pattern,
    )
