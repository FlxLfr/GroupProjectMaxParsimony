# Part 2: Sankoff and Fitch

**Lecture:** handout chapter 3, sections __ (Fitch) and __ (Sankoff) (fill in).

**Input:** a `Tree`, the `PatternData`, a `CostMatrix` (k x k, zero diagonal).

**Output:** the parsimony score = sum over patterns of weight x minimum cost;
optionally the cost per pattern.

**Algorithm (Sankoff):** dynamic programming from the leaves to a root.
Leaf: cost 0 for allowed states, infinity otherwise. Internal node v:
S_v(i) = sum over children c of min_j (cost[i,j] + S_c(j)).
Site score = min_i S_root(i). Implemented for all patterns at once with NumPy,
time O(n_nodes x n_patterns x k^2).

**Algorithm (Fitch):** state sets as bit masks; intersection if non-empty,
otherwise union and +1. Only for unit costs; used as an independent check.

**Tests:** `tests/test_part2_scoring.py`: four taxa, three sites, all three
topologies counted by hand (scores 4, 5, 6), the same with a
transition/transversion matrix (5), weights, independence of the root,
Fitch = Sankoff on random data with unit costs.
