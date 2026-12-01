# mptree: Maximum Parsimony Tree Search

Group project BIOINF4103 Sequence Bioinformatics, WS 2026/27, topic 2.

The tool reads a multiple alignment (aligned FASTA or PHYLIP) and a cost matrix,
searches for a tree of minimum parsimony score with NNI moves (hill climbing,
simulated annealing, great deluge) and writes the best tree in Newick format
together with its score.

## Status

| Part | Content | Status |
|------|---------|--------|
| 1 | Alignment parsing, site pattern compression, unrooted tree, Newick | done |
| 2 | Sankoff (weighted parsimony), Fitch as a check | done |
| 3 | Starting tree: random stepwise addition, neighbor joining | open |
| 4 | NNI moves (apply, undo, enumerate neighbours) | open |
| 5 | Views: per-edge Sankoff vectors, fast NNI scoring, lazy updates | open |
| 6 | Search modes: hill climbing, simulated annealing, great deluge, restarts | open |
| 7 | Command line, tests against exhaustive search (<= 8 taxa) | open |
| 8 | Extension (to be decided) | open |

## Language

Python 3.10+ with NumPy. Sankoff and Fitch work on all site patterns at once
(vectorised), so the per-pattern loops run in NumPy, not in Python. The runtime
handicap against MPBoot and TNT (C/C++) is discussed in the report.

## Setup

```bash
python -m pip install -r requirements.txt     # Windows: py -m pip install -r requirements.txt
python -m pytest                              # run the test suite
```

## Usage (so far)

Score a given tree:

```bash
python -m mptree score data/examples/four_taxa.fasta "((A,B),(C,D));"
python -m mptree score data/examples/five_taxa.phy "((Alpha,Beta),Gamma,(Delta,Epsilon));" --cost data/costs/ts_tv.txt
```

Without `--cost` unit costs on ACGT are used. Cost matrix format: see
`data/costs/ts_tv.txt`.

## Layout

```
mptree/            the tool
  alignment.py     part 1: FASTA/PHYLIP reader, site patterns
  tree.py          part 1: unrooted binary tree, Newick, splits
  costmatrix.py    cost matrix reader
  scoring.py       part 2: Sankoff and Fitch
  __main__.py      command line
tests/             one test file per part
data/examples/     tiny alignments used by the tests
data/costs/        cost matrices
docs/specs/        short specification of each part
docs/meeting-log.md
```
