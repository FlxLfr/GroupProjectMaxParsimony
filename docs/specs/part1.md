# Part 1: Alignment parsing, site patterns, trees

**Lecture:** handout chapter 3 (phylogenetics), section __ (fill in).

**Input:** an aligned FASTA or relaxed PHYLIP file (sequential or interleaved);
a Newick string or file.

**Output:**
- `Alignment`: taxon names and equally long sequences.
- `PatternData`: the distinct alignment columns (patterns) with their weight
  (number of occurrences), each character stored as the set of states it
  allows (IUPAC codes, gaps and `?`/`N` = any state). Shape
  `(n_taxa, n_patterns, n_states)`.
- `Tree`: unrooted binary tree, leaves `0..n-1` = taxa in alignment order,
  internal nodes `n..2n-3`, adjacency lists; Newick reader and writer.

**Data structures and decisions:**
- Gaps are treated as missing data (not as a fifth state).
- Patterns keep the order of first occurrence; `site_to_pattern` maps back.
- A rooted Newick tree is unrooted by removing the root. Multifurcations are
  rejected. Branch lengths and internal labels are ignored.
- Tree equality is tested via splits (bipartitions), which later also give
  the Robinson-Foulds distance.
- Traversals are iterative so that 200-taxon caterpillars do not hit Python's
  recursion limit.

**Tests:** `tests/test_part1_alignment.py`, `tests/test_part1_tree.py`
(five-taxon tree: 7 edges, 2 internal edges, the two splits, Newick round
trip, rooted = unrooted).
