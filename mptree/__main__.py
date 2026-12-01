"""Command line interface (part 7 will add the tree search).

For now there is one command, ``score``, which prints the parsimony score of
a given tree:

    python -m mptree score data/examples/four_taxa.fasta "((A,B),(C,D));"
    python -m mptree score aln.phy tree.nwk --cost data/costs/ts_tv.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .alignment import DNA_STATES, compress_patterns, read_alignment
from .costmatrix import read_cost_matrix, unit_costs
from .scoring import fitch_score, sankoff_score
from .tree import Tree


def _read_tree_arg(arg: str, names: list[str]) -> Tree:
    """The tree argument is either a Newick file or a Newick string."""
    path = Path(arg)
    text = path.read_text() if path.is_file() else arg
    return Tree.from_newick(text, names)


def cmd_score(args: argparse.Namespace) -> int:
    aln = read_alignment(args.alignment)
    cost = read_cost_matrix(args.cost) if args.cost else unit_costs(DNA_STATES)
    data = compress_patterns(aln, cost.states)
    tree = _read_tree_arg(args.tree, aln.names)

    score = sankoff_score(tree, data, cost)
    print(f"taxa: {aln.n_taxa}  sites: {aln.n_sites}  patterns: {data.n_patterns}")
    print(f"Sankoff score: {score:g}")
    if cost.is_unit:
        print(f"Fitch score:   {fitch_score(tree, data)}")
    print(tree.to_newick())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mptree",
                                     description="Maximum parsimony tree search")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("score", help="parsimony score of a given tree")
    p.add_argument("alignment", help="aligned FASTA or PHYLIP file")
    p.add_argument("tree", help="Newick file or Newick string")
    p.add_argument("--cost", help="cost matrix file (default: unit costs on ACGT)")
    p.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
