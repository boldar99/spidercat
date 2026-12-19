import itertools

import networkx as nx
import numpy as np
from pysat.card import CardEnc, EncType
from pysat.formula import CNF
from pysat.solvers import Solver

from spidercat.utils import ed


def find_marking_property_violation(G: nx.Graph, markings: dict[tuple[int, int], int], T: int) -> set[int] | None:
    """
    Verifies that for every cut of size <= T, the markings satisfy the condition:
    Even if we distribute the cut-marks to maximize the smaller side (balance the sides),
    that smaller side is still <= the cut size.
    """
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    total_marks = sum(markings.values())
    # Cache incident marks in both directions, independent of vertex labels.
    incident = {
        u: [(v, markings.get((u, v), markings.get((v, u), 0))) for v in G[u]]
        for u in nodes
    }

    for k in range(1, n // 2 + 1):
        for S in itertools.combinations(nodes, k):
            S_set = set(S)

            cut_size = 0
            marks_S_doubled = 0  # Counts internal edges twice
            marks_on_cut = 0

            possible_small_cut = True

            # Calculate Cut Size and Internal Marks for S
            for u in S:
                for v, marks in incident[u]:
                    if v in S_set:
                        # Internal edge (we will encounter this again from v's side)
                        marks_S_doubled += marks
                    else:
                        # Boundary edge
                        cut_size += 1
                        marks_on_cut += marks

                    # Optimization: Stop if cut exceeds T
                    if cut_size > T:
                        possible_small_cut = False
                        break
                if not possible_small_cut:
                    break

            if possible_small_cut:
                # The smaller side is bounded by half the total and by the
                # most marks either side can reach with all cut marks assigned to it.
                inside = marks_S_doubled // 2
                max_A = inside + marks_on_cut
                max_B = total_marks - inside
                if min(max_A, max_B, total_marks // 2) > cut_size:
                    return S_set

    return None


class GraphMarker:
    """Find exactly num_marks marks, or return None if no marking was found.

    The SAT constraints are exact for the local tree cuts of a high-girth cubic
    graph. The generators separately exclude nonlocal cuts and cap T at n//2 - 1.
    """

    def __init__(self, G, path_cover=None, num_marks=None):
        self.G = G
        self.path_cover = path_cover
        self.num_marks = num_marks
        self.L = nx.line_graph(G)

        # Create a mapping from edge (node in L) to SAT variable ID (1, 2, 3...)
        self.edge_to_id = {edge: i + 1 for i, edge in enumerate(self.L.nodes())}

        # Track the highest ID used so far (needed for generating new aux variables)
        self.top_id = len(self.edge_to_id)

        # Precompute cover and non-cover edges for quick reuse
        if self.path_cover is not None:
            cover_edge_sorted_set = set()
            for path in self.path_cover:
                for u, v in itertools.pairwise(path):
                    cover_edge_sorted_set.add(ed(u, v))

            # Preserve ordering consistent with G.edges()
            self.cover_edges = [e for e in self.G.edges() if tuple(sorted(e)) in cover_edge_sorted_set]
            self.non_cover_edges = [e for e in self.G.edges() if tuple(sorted(e)) not in cover_edge_sorted_set]
        else:
            self.cover_edges = []
            self.non_cover_edges = list(self.G.edges())

    def _get_id(self, u, v):
        """Helper to get edge ID safely handling (u,v) vs (v,u) ordering."""
        if (u, v) in self.edge_to_id:
            return self.edge_to_id[(u, v)]
        if (v, u) in self.edge_to_id:
            return self.edge_to_id[(v, u)]
        raise ValueError(f"Edge ({u}, {v}) not found in Line Graph mapping.")

    def _cycle_paths(self, min_size: int) -> list[tuple[int, int]]:
        """Split the numbered cycle into balanced unmarked paths.

        A set of s < 2*min_size vertices can contain at most one whole path. Each
        partially covered path contributes at least one incident unmarked edge
        per covered vertex. Thus a local tree touches at least s-1 unmarked
        edges out of 2s+1, leaving at most s+2 marked edges.
        """
        n = len(self.G)
        # A forest of k paths uses n-k unmarked edges.
        k = n - (self.G.number_of_edges() - self.num_marks)
        if not 1 <= k <= n // min_size or not all(self.G.has_edge(i, (i + 1) % n) for i in range(n)):
            return []
        starts = {i * n // k for i in range(k)}
        return [(i - 1, i) for i in range(1, n) if i not in starts]

    def _solve_cnf(self, cnf, T, unmarked_hint=None):
        if self.num_marks is None:
            raise ValueError("Specify the exact number of marks with num_marks.")
        if not 0 <= self.num_marks <= len(self.edge_to_id):
            return None

        self._add_end_constraint(cnf)
        # Count only edge variables, keeping IDs above all auxiliary variables.
        count = CardEnc.equals(
            lits=list(self.edge_to_id.values()), bound=self.num_marks,
            top_id=max(self.top_id, cnf.nv), encoding=EncType.totalizer,
        )
        cnf.extend(count.clauses)
        with Solver(name="cadical195", bootstrap_with=cnf.clauses) as solver:
            if T == 5 and not self.path_cover:
                # A perfect matching of unmarked edges gives each vertex one
                # unmarked neighbour. Use it only to suggest decision phases.
                matching = nx.max_weight_matching(self.G, maxcardinality=True)
                hint = [-self._get_id(u, v) for u, v in matching]
                consistent, phases = solver.propagate(assumptions=hint)
                if consistent:
                    solver.set_phases(phases)
            # Check the candidate against the full CNF. If it fails, release
            # the assumptions so every valid marking remains available.
            if not unmarked_hint and T == 7 and not self.path_cover:
                unmarked_hint = self._cycle_paths(3)
            candidate = [-self._get_id(u, v) for u, v in unmarked_hint] if unmarked_hint else []
            solved = bool(candidate) and solver.solve(assumptions=candidate)
            if not solved and not solver.solve():
                return None
            model = set(solver.get_model())

        return {(u, v): int(self._get_id(u, v) in model) for u, v in self.G.edges()}

    def _add_end_constraint(self, cnf):
        if not self.path_cover:
            return
        # Each end must claim a distinct marked edge outside the path cover.
        covered = {ed(u, v) for u, v in self.cover_edges}
        next_id = max(self.top_id, cnf.nv)
        claims = {}
        for path in self.path_cover:
            u = path[-1]
            choices = []
            for v in self.G[u]:
                if ed(u, v) in covered:
                    continue
                edge = self._get_id(u, v)
                next_id += 1
                choices.append(next_id)
                cnf.append([-next_id, edge])
                # Only the two ends of this edge can claim it.
                if edge in claims:
                    cnf.append([-next_id, -claims[edge]])
                claims[edge] = next_id
            cnf.append(choices)

    def solve_t_2(self):
        ret = {e: 2 for e in self.G.edges()}
        if self.num_marks is None:
            return ret
        if not 0 <= self.num_marks <= 2 * len(ret):
            return None
        sum = 2 * len(ret)
        i = 0
        keys = list(ret.keys())
        while sum > self.num_marks and i < len(keys):
            ret[keys[i]] -= 1
            sum -= 1
            i = (i + 1) % len(keys)
        return ret

    def solve_t_3(self):
        ret = {e: 1 for e in self.G.edges()}
        if self.num_marks is None:
            return ret
        if not 0 <= self.num_marks <= len(ret):
            return None
        sum = len(ret)
        # order matters here.
        # Q: what happens if num_marks < number of paths?
        # A: need ancilla.
        for e in self.cover_edges + self.non_cover_edges:
            if sum > self.num_marks:
                if e in ret:
                    ret[e] -= 1
                    sum -= 1
            else:
                break
        return ret

    def _add_cnf_t_4(self, cnf):
        # Every marked edge has an unmarked neighbour.
        for e in self.L:
            cnf.append([-self.edge_to_id[e]] + [-self.edge_to_id[f] for f in self.L[e]])

    def _add_cnf_branches(self, cnf, T):
        """Enforce all tree cuts through T by splitting each tree at its centre.

        A tree of s vertices touches at most s+2 marks iff its three branches
        contribute at most 3 in total. Each branch contributes the marks it
        touches (including the connecting edge) minus its number of vertices.
        """
        # Every subcubic tree with <= T-2 vertices fits one of these shapes.
        # Each length is an upper bound, so smaller trees are included too.
        shapes = {
            5: [(1, 1, 0)],
            6: [(1, 1, 1), (2, 1, 0)],
            7: [(2, 1, 1), (2, 2, 0)],
        }[T]
        layouts = sorted({p for shape in shapes for p in itertools.permutations(shape)})

        def at_least(literals, k):
            """Return a SAT variable equivalent to at least k of these (<=5) literals."""
            flag = max(self.top_id, cnf.nv) + 1
            for group in itertools.combinations(literals, k):
                cnf.append([flag, *(-x for x in group)])
            for group in itertools.combinations(literals, len(literals) - k + 1):
                cnf.append([-flag, *group])
            return flag

        # Share the incident-mark thresholds across all centres and orientations.
        incident = {u: [self._get_id(u, v) for v in self.G[u]] for u in self.G}
        single = {u: (at_least(ids, 2), at_least(ids, 3)) for u, ids in incident.items()}
        pair = {}
        if T >= 6:
            for u, w in self.G.edges:
                ids = sorted(set(incident[u]) | set(incident[w]))
                pair[u, w] = pair[w, u] = (at_least(ids, 3), at_least(ids, 4))

        for v in self.G:
            branches = []
            for u in sorted(self.G[v]):
                # For each length, store (best score >= 1, best score >= 2).
                # Length zero contributes just the mark on the connecting edge.
                edge = self._get_id(v, u)
                marks_ge2, marks_ge3 = single[u]
                scores = [(edge, None), (at_least([edge, marks_ge2], 1), marks_ge3)]
                if T >= 6:
                    left, right = (pair[u, w] for w in self.G[u] if w != v)
                    scores.append((
                        at_least([edge, marks_ge2, left[0], right[0]], 1),
                        at_least([marks_ge3, left[1], right[1]], 1),
                    ))
                branches.append(scores)

            # The size-4 cut forbids score 3 on a two-vertex branch. Thus
            # the minimal violations are permutations of (2,2,0) and (2,1,1).
            clauses = set()
            for layout in layouts:
                scores = [branch[k] for branch, k in zip(branches, layout, strict=True)]
                ge1, ge2 = zip(*scores)
                for a, b in itertools.combinations(ge2, 2):
                    if a is not None and b is not None:
                        clauses.add((-a, -b))
                for i, high in enumerate(ge2):
                    if high is not None:
                        clauses.add((-high, -ge1[(i + 1) % 3], -ge1[(i + 2) % 3]))
            cnf.extend(sorted(clauses))

    def _find_subtrees_of_size(self, size):
        """
        Generates all connected subgraphs (sets of nodes) of a specific size.
        Returns a list of node-sets (tuples).
        """
        if size < 1:
            return []
        # Start with all single nodes
        subgraphs = {(n,) for n in self.G}

        # If requested size is 1, return the singletons that are trivially trees
        if size == 1:
            return list(subgraphs)

        # Grow connected vertex sets. The caller checks that each induces a tree.
        for _ in range(size - 1):
            new_subgraphs = set()
            for sg in subgraphs:
                sg_set = set(sg)
                # Find all neighbors of the current subgraph
                neighbors = set()
                for node in sg:
                    for neighbor in self.G.neighbors(node):
                        if neighbor not in sg_set:
                            neighbors.add(neighbor)

                # Create new larger subgraphs by adding one neighbor
                for neighbor in neighbors:
                    new_nodes = tuple(sorted(list(sg) + [neighbor]))
                    new_subgraphs.add(new_nodes)

            subgraphs = new_subgraphs

        return list(subgraphs)

    def _add_cnf_subtree_condition(self, cnf, T):
        """
        Constraint: For every subtree of size T-2:
        The sum of marks on (Internal Edges + Outgoing Edges) must be <= T.
        """

        # Generate all node sets of size T-2
        candidate_node_sets = self._find_subtrees_of_size(T - 2)

        for nodes in candidate_node_sets:
            # Verify it is a tree (as per specification)
            subG = self.G.subgraph(nodes)
            if not nx.is_tree(subG):
                raise ValueError(f"Expected a tree on {nodes} for the size-{T} cut constraint.")

            relevant_edge_ids = set()

            # Identify Edges
            for u in nodes:
                for v in self.G.neighbors(u):
                    relevant_edge_ids.add(self._get_id(u, v))

            # Create "At Most T" constraint
            limit = CardEnc.atmost(lits=list(relevant_edge_ids), bound=T,
                                   top_id=max(self.top_id, cnf.nv), encoding=EncType.totalizer)
            cnf.extend(limit.clauses)

    def _tree_cover(self, size, *, ring_only=False):
        """Try a forest of nonadjacent short trees and trees one vertex larger.

        This bounded SAT search is sufficient, not necessary. For a numbered
        Hamiltonian cycle, try only contiguous segments before arbitrary trees.
        """
        n = len(self.G)
        k = self.num_marks - (self.G.number_of_edges() - n)
        num_short = (size + 1) * k - n
        if not 0 <= num_short <= k:
            return None
        if ring_only and (2 * num_short > k or not all(
                self.G.has_edge(i, (i + 1) % n) for i in range(n))):
            return None
        cnf = CNF()
        flags = {v: i for i, v in enumerate(self.G, 1)}
        covers = {v: [] for v in self.G}
        trees = {}
        short = []
        for length in (size, size + 1):
            if ring_only:
                candidates = (tuple((i + j) % n for j in range(length)) for i in range(n))
            else:
                candidates = self._find_subtrees_of_size(length)
            for tree in candidates:
                x = n + len(trees) + 1
                trees[x] = tree
                if length == size:
                    short.append(x)
                for v in tree:
                    covers[v].append(x)
                    cnf.append([-x, flags[v] if length == size else -flags[v]])
        for options in covers.values():
            cnf.append(options)
            cnf.extend(CardEnc.atmost(options, bound=1, top_id=cnf.nv).clauses)
        # Two adjacent vertices in short trees must be in the same tree.
        for u, v in self.G.edges:
            shared = [x for x in covers[u] if len(trees[x]) == size and v in trees[x]]
            cnf.append([-flags[u], -flags[v], *shared])
        cnf.extend(CardEnc.equals(short, bound=num_short, top_id=cnf.nv,
                                  encoding=EncType.seqcounter).clauses)
        with Solver(name="cadical195", bootstrap_with=cnf.clauses) as solver:
            solver.conf_budget(15_000)
            if not solver.solve_limited():
                return None
            return [e for x in solver.get_model() if x in trees for e in self.G.subgraph(trees[x]).edges]

    def _forest_marking(self, unmarked, T):
        """Certify local bounds by counting whole components of an unmarked forest."""
        forest = nx.Graph()
        forest.add_nodes_from(self.G)
        forest.add_edges_from(unmarked)
        if (self.G.number_of_edges() - forest.number_of_edges() != self.num_marks
                or not all(self.G.has_edge(u, v) for u, v in forest.edges)
                or not nx.is_forest(forest)):
            return None
        sizes = {v: len(c) for c in nx.connected_components(forest) for v in c}
        # A connected set of <= T-2 vertices can contain at most one
        # whole component. At even T two minimum-size trees would just fit,
        # so they must not be adjacent.
        minimum = (T - 1) // 2
        if min(sizes.values()) < minimum:
            return None
        if T % 2 == 0 and any(sizes[u] == sizes[v] == minimum and not forest.has_edge(u, v)
                              for u, v in self.G.edges):
            return None
        return {e: int(not forest.has_edge(*e)) for e in self.G.edges}

    def find_solution(self, T, *, unmarked_hint=None):
        """Return exact-count marks. For T=9..11, None means construction failed."""
        if T == 2:
            return self.solve_t_2()
        if T == 3:
            return self.solve_t_3()

        if T in (9, 10, 11) and (self.num_marks is None or self.path_cover):
            raise NotImplementedError(f"T={T} requires an exact count and no path cover.")
        if T in (8, 9, 10, 11) and not self.path_cover and self.num_marks is not None:
            if unmarked_hint:
                marks = self._forest_marking(unmarked_hint, T)
                if marks is not None:
                    return marks
            if T % 2:
                return self._forest_marking(self._cycle_paths((T - 1) // 2), T)
            size = (T - 2) // 2
            candidate = self._tree_cover(size, ring_only=True) or self._tree_cover(size)
            if candidate:
                marks = self._forest_marking(candidate, T)
                if marks is not None:
                    return marks
            if T == 10:
                return None

        if T not in (4, 5, 6, 7, 8):
            raise NotImplementedError

        cnf = CNF()
        self._add_cnf_t_4(cnf)
        if T >= 5:
            self._add_cnf_branches(cnf, min(T, 7))
        if T == 8:
            self._add_cnf_subtree_condition(cnf, 8)
        return self._solve_cnf(cnf, T, unmarked_hint)


if __name__ == '__main__':
    from spidercat.draw import visualize_cat_state_base

    G = nx.from_edgelist(
        [(0, 17), (0, 1), (0, 12), (1, 2), (1, 6), (2, 3), (2, 14), (3, 4), (3, 9), (4, 5), (4, 16), (5, 6), (5, 11),
         (6, 7), (7, 8), (7, 13), (8, 9), (8, 17), (9, 10), (10, 11), (10, 15), (11, 12), (12, 13), (13, 14), (14, 15),
         (15, 16), (16, 17)]
    )
    ham_path = list(range(18))
    marker = GraphMarker(G, path_cover=[ham_path], num_marks=16)
    pos = {0: np.array([1.00000000e+00, 2.80364046e-08]), 1: np.array([0.93969262, 0.34202015]),
           2: np.array([0.76604444, 0.64278759]), 3: np.array([0.49999998, 0.86602546]),
           4: np.array([0.17364824, 0.98480774]), 5: np.array([-0.17364818, 0.98480774]),
           6: np.array([-0.50000004, 0.8660254]), 7: np.array([-0.76604441, 0.64278765]),
           8: np.array([-0.93969259, 0.34202024]), 9: np.array([-9.99999970e-01, -5.93863707e-08]),
           10: np.array([-0.93969259, -0.34202012]), 11: np.array([-0.76604447, -0.64278754]),
           12: np.array([-0.49999989, -0.86602541]), 13: np.array([-0.17364812, -0.98480775]),
           14: np.array([0.17364818, -0.98480769]), 15: np.array([0.49999992, -0.86602541]),
           16: np.array([0.76604432, -0.64278772]), 17: np.array([0.93969256, -0.34202033])}
    # This graph has a nonlocal cut of size six.
    t = 5
    marks = marker.find_solution(t)
    if marks is None:
        raise SystemExit("No marking with 16 marks exists.")
    print(marks)
    visualize_cat_state_base(G, list(itertools.pairwise(ham_path)), marks, pos=pos)
    print(find_marking_property_violation(G, marks, t))
    print(sum(marks.values()))
