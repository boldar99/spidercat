import random
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from spidercat.graphs_known import known_cubic_graph
from spidercat.nonlocal_cut import has_small_nonlocal_cut
from spidercat.utils import graph_exists_with_girth


def draw_circular_cubic_graph(G: nx.Graph) -> None:
    """
    Draws the graph using a circular layout.
    """
    # Ensure nodes are sorted so the layout follows the index order 0, 1, ... N-1
    # This respects the circle logic [(i, (i+1) % N)...] visually.
    pos = nx.circular_layout(G)

    plt.figure(figsize=(4, 4))
    nx.draw(
        G,
        pos=pos,
        with_labels=True,
        node_color='lightblue',
        edge_color='gray',
    )
    plt.show()


def random_circular_cubic_graph(N: int) -> nx.Graph:
    """
    Constructs a random circular cubic graph.

    The circle is always [(i, (i+1) % N) for i in range(N)].
    Adds a random perfect matching (chords) such that no chord overlaps with the circle.
    """
    if N % 2 != 0:
        raise ValueError("N must be even to create a cubic graph.")
    if N < 4:
        raise ValueError("N must be at least 4.")

    while True:
        # 1. Initialize Graph and add the Cycle
        G = nx.Graph()
        G.add_nodes_from(range(N))

        cycle_edges = [(i, (i + 1) % N) for i in range(N)]
        G.add_edges_from(cycle_edges)

        # 2. Try to find a valid random perfect matching for the chords
        # (Every node needs exactly 1 more edge to become Degree 3)
        nodes = list(range(N))
        random.shuffle(nodes)

        chords = []
        valid_matching = True

        # Iterate through the shuffled nodes in pairs: (0,1), (2,3), etc.
        for i in range(0, N, 2):
            u, v = nodes[i], nodes[i + 1]

            # Constraint: The chord cannot be an edge that already exists in the circle.
            # Neighbors of u in the circle are (u+1)%N and (u-1)%N.
            if v == (u + 1) % N or v == (u - 1) % N:
                valid_matching = False
                break

            chords.append((u, v))

        # If we found a matching where no edge overlaps the circle, we are done.
        if valid_matching:
            G.add_edges_from(chords)
            return G


def _search_lcf(N: int, min_girth: int, period: int, max_steps: int) -> tuple[nx.Graph | None, int]:
    """Pair residues modulo period, returning the graph and search steps used.

    Each chord repeats every period vertices. With period N, the same search
    explores unrestricted perfect matchings on the ring.
    """
    adj = [[(i - 1) % N, (i + 1) % N] for i in range(N)]
    steps = 0

    def forbidden(u):
        # A path of length <= min_girth - 2 would form a short cycle.
        # Always exclude ring neighbors, even for min_girth below three.
        seen = {u}
        frontier = {u}
        for _ in range(max(1, min_girth - 2)):
            frontier = {v for i in frontier for v in adj[i]} - seen
            seen.update(frontier)
        return seen

    def solve(free):
        nonlocal steps
        steps += 1
        if not free:
            return True

        u = free[0]
        blocked = forbidden(u)
        candidates = [v for r in free[1:] for v in range(r, N, period) if v not in blocked]
        # Within one residue class only antipodal chords give a matching.
        if (N // 2) % period == 0 and u + N // 2 not in blocked:
            candidates.append(u + N // 2)
        random.shuffle(candidates)

        for v in candidates:
            if steps >= max_steps:
                break
            r = v % period
            # Antipodal pairs within one class would otherwise be added twice.
            stop = N // 2 if r == u else N
            added = []
            for offset in range(0, stop, period):
                a, b = u + offset, (v + offset) % N
                # Earlier copies can create new short paths for later copies.
                if offset and b in forbidden(a):
                    break
                adj[a].append(b)
                adj[b].append(a)
                added.append((a, b))
            else:
                if solve([i for i in free[1:] if i != r]):
                    return True

            for a, b in added:
                adj[a].pop()
                adj[b].pop()
        return False

    residues = list(range(period))
    random.shuffle(residues)
    if not solve(residues):
        return None, steps
    shifts = [adj[i][-1] - i for i in range(period)]
    return nx.LCF_graph(N, shifts, N // period), steps


def random_circular_graph_with_girth(N: int, min_girth: int, max_steps: int = 100_000) -> nx.Graph | None:
    """Try known circular graphs, periodic LCF patterns, then unrestricted chords.

    max_steps bounds the total number of recursive search nodes across periods.
    """
    if not graph_exists_with_girth(N, min_girth):
        return None
    # The Petersen graph is the only cubic graph of girth five on ten
    # vertices and is not Hamiltonian. Smaller girths remain possible.
    if N <= 10 and min_girth >= 5:
        return None
    known = known_cubic_graph(N, min_girth, circular=True)
    if known is not None:
        return known
    if max_steps <= 0:
        return None

    sys.setrecursionlimit(max(sys.getrecursionlimit(), N + 100))
    # Try short patterns first, reserving at least half the budget for
    # unrestricted matchings. Avoid forcing a single repeated chord pair.
    periods = [p for p in range(4, N // 2 + 1) if N % p == 0]
    per_period = max_steps // (2 * len(periods)) if periods else 0
    for period in periods:
        if per_period < period // 2 + 1:
            break
        graph, used = _search_lcf(N, min_girth, period, per_period)
        if graph is not None:
            return graph
        max_steps -= used

    graph, _ = _search_lcf(N, min_girth, N, max_steps)
    return graph


def circular_double_edge_swap(G: nx.Graph, nswap: int = 1, max_tries: int = 100) -> None:
    """
    Performs double edge swaps on the 'chords' of a circular cubic graph.

    Assumptions:
    1. G is 3-regular.
    2. G contains the cycle edges [(i, (i+1)%N) for i in range(N)].

    This function preserves the 3-regularity and the outer circle structure.
    It modifies G in place.
    """
    if len(G) < 4:
        raise ValueError("Graph must have at least 4 nodes.")

    N = len(G)

    # Helper: Check if an edge (u, v) is part of the fixed circle
    def is_ring_edge(u, v):
        diff = abs(u - v)
        return diff == 1 or diff == N - 1

    for _ in range(nswap):
        # 1. Identify all chords
        # Since the graph changes, we must re-scan for chords (or track them)
        # Filter out the ring edges.
        chords = [e for e in G.edges() if not is_ring_edge(*e)]

        if len(chords) < 2:
            raise ValueError("Not enough chords to perform a swap.")

        swap_successful = False

        for attempt in range(max_tries):
            (u, v), (x, y) = random.sample(chords, 2)

            if random.random() < 0.5:
                new_1, new_2 = (u, x), (v, y)
            else:
                new_1, new_2 = (u, y), (v, x)

            # 3. Validation: Ring Collision
            # We must ensure the new "chords" are not actually existing ring edges.
            # We don't need to check if they are existing *chords*, because u only
            # has one chord (to v), so u cannot already have a chord to x.
            if G.has_edge(*new_1) or G.has_edge(*new_2):
                continue

            # 4. Apply Swap
            G.remove_edge(u, v)
            G.remove_edge(x, y)
            G.add_edge(*new_1)
            G.add_edge(*new_2)

            swap_successful = True
            break

        if not swap_successful:
            pass


def girth_non_decreasing_circular_double_edge_swap(G: nx.Graph, nswap: int = 1, max_tries: int = 100) -> int:
    """
    Performs `nswap` double edge swaps on the chords of a circular cubic graph,
    ensuring that the girth never decreases.

    Args:
        G: The graph (modified in place).
        nswap: Number of successful swaps to perform.
        max_tries: Maximum attempts per swap to find a valid move.

    Returns:
        int: The number of successful swaps performed (may be less than nswap if max_tries is hit).
    """
    N = len(G)

    # Helper: Identify ring edges to protect them
    def is_ring_edge(u, v):
        diff = abs(u - v)
        return diff == 1 or diff == N - 1

    swaps_done = 0

    for _ in range(nswap):
        # 1. Calculate current baseline girth at the start of this step
        # We must re-calculate this every time because a previous swap might have
        # increased the girth, raising the bar for future swaps.
        current_girth = nx.girth(G)
        chords = [e for e in G.edges() if not is_ring_edge(*e)]
        if len(chords) < 2:
            raise ValueError("Not enough chords to perform a swap.")

        success = False
        for attempt in range(max_tries):
            # 2. Pick two random chords
            (u, v), (x, y) = random.sample(chords, 2)

            # Determine swap configuration
            if random.random() < 0.5:
                target_1, target_2 = (u, x), (v, y)
            else:
                target_1, target_2 = (u, y), (v, x)

            # 3. Check for Ring Collisions
            # The new edges must not duplicate existing ring edges
            if G.has_edge(*target_1) or G.has_edge(*target_2):
                continue

            # 4. Girth Safety Check
            # We must verify that adding target_1 and target_2 doesn't create
            # a cycle smaller than current_girth.
            G.remove_edge(u, v)
            G.remove_edge(x, y)
            G.add_edge(*target_1)
            G.add_edge(*target_2)

            # Check shortest path for first new edge
            # d1 = nx.shortest_path_length(G, target_1[0], target_1[1])
            # d2 = nx.shortest_path_length(G, target_2[0], target_2[1])
            new_girth = nx.girth(G)
            if new_girth < current_girth:
                # Revert and fail attempt
                G.add_edge(u, v)
                G.add_edge(x, y)
                G.remove_edge(*target_1)
                G.remove_edge(*target_2)
                continue
            else:
                pass

            # 5. Apply Swap (Commit)
            # If we are here, the new local cycles are >= current_girth.
            # (Removing edges cannot decrease girth, so we are safe).
            success = True
            swaps_done += 1
            break

        if not success:
            # If we fail max_tries times for a single swap, we likely can't
            # improve/maintain the graph further or it's too constrained.
            break

    return swaps_done


def generate_disjoint_arcs(N, K):
    def _search(k_left, min_start, first_start):
        if k_left == 0:
            yield ()
            return

        # Search for the next arc
        # We limit 's' to N to prevent generating rotated duplicates of the same set
        for s in range(min_start, N):
            for l in range(2, N // 2):
                e = s + l

                # Constraint: Check if arc wraps around and hits the first arc
                # logic: (End of this arc) + 2 <= (Start of first arc + N)
                if e + 2 > N + first_start:
                    break

                for tail in _search(k_left - 1, e + 2, first_start):
                    yield ((s, e % N),) + tail

    # Main Loop: Select the first arc
    for s in range(N):
        for l in range(2, N // 2):
            e = s + l
            # Check if first arc is already too long for the cycle wrap
            if e + 2 > N + s:
                break

            for tail in _search(K - 1, e + 2, s):
                yield ((s, e % N),) + tail


# TODO: This can be sped up by only looking at slices, and outgoing edges from the slices.
def _find_t_non_local_cut(G: nx.Graph, T: int) -> list[int] | None:
    """
    Finds a T-non-local cut in a circular 3-regular graph.

    Instead of checking only contiguous segments, this checks ALL valid
    unions of disjoint arcs that satisfy the boundary condition 2*K <= T.

    Args:
        G: A 3-regular graph with nodes 0..N-1 forming a Hamiltonian cycle.
        T: The boundary threshold.

    Returns:
        list[int]: The list of nodes in the cut if found, otherwise None.
    """
    N = G.number_of_nodes()

    # 1. Precompute Chord Map for O(1) lookups
    chord_map = np.zeros(N, dtype=int)
    for u in range(N):
        prev_and_next_nodes = (u - 1) % N, (u + 1) % N
        [last_neighbour] = [n for n in G.neighbors(u) if n not in prev_and_next_nodes]
        chord_map[u] = last_neighbour

    # --- MAIN SOLVER ---

    # We only check K up to T // 2.
    # For T=6, we check K=1, K=2, K=3.
    max_k = T // 2

    for k in range(1, max_k + 1):
        for arcs in generate_disjoint_arcs(N, k):
            # 'arcs' is a tuple of (start, length) tuples

            # 1. Construct the Vertex Set S
            # We build the set to check internal chords efficiently
            S_array = np.zeros(N, dtype=bool)
            S_list = []
            the_other_side = set()

            for start, end in arcs:
                node = start
                stop_at_node = (end + 1) % N
                while node != stop_at_node:
                    S_array[node] = True
                    S_list.append(node)
                    the_other_side.add(chord_map[node])
                    node = (node + 1) % N

            # Optimization: Symmetry Check
            if len(S_list) > N // 2:
                continue

            # 2. Calculate Metrics
            # Ring Cuts = 2 * k (Each arc cuts 2 ring edges)
            ring_cuts = 2 * k
            the_other_side -= set(S_list)
            chord_cuts = len(the_other_side)
            internal_chords = len(S_list) - chord_cuts

            # Correct double counting
            internal_chords //= 2

            # 3. Verify Conditions
            # A. Small Boundary
            total_cut = ring_cuts + chord_cuts
            if total_cut > T:
                continue

            # B. Non-Local (Cycle) Condition
            # Topology check: Induced Edges >= Nodes?
            # Induced Edges = (Nodes - k) + Internal Chords  [Each arc of len L has L-1 edges]
            # Condition: (Nodes - k + Internal Chords) >= Nodes
            # Simplifies to: Internal Chords >= k
            if internal_chords >= k:
                return S_list

    return None

def _has_small_nonlocal_cut(G, T):
    return _find_t_non_local_cut(G, T) is not None


def _pair_chords(G, left, right, count, T):
    """Consume shuffled endpoints, rejecting chords that create a cycle of length <= T."""
    chords = []
    for _ in range(count):
        u = left.pop()
        blocked = nx.single_source_shortest_path_length(G, u, cutoff=T - 1)
        for j in range(len(right) - 1, -1, -1):
            if right[j] not in blocked:
                v = right.pop(j)
                G.add_edge(u, v)
                chords.append((u, v))
                break
        else:
            return None
    return chords


def circular_graph_with_unmarked_paths(N: int, num_marks: int, T: int, max_tries: int = 100):
    """Build a circular cubic graph together with a marking candidate for T=4, 6 or 8.

    Partition the vertices into unmarked paths of s and s+1 vertices, where
    2s = T-2. Keep distinct short paths nonadjacent. A connected set of at
    most 2s vertices then contains at most one complete path, so it touches
    at least its size minus one unmarked edges, as required for local cuts.
    """
    if T not in (4, 6, 8) or not graph_exists_with_girth(N, T + 1):
        return None
    s = T // 2 - 1
    # A forest of k paths leaves 3N/2 - (N-k) marked edges.
    k = num_marks - N // 2
    short_count = (s + 1) * k - N
    long_count = k - short_count
    # Separate short paths on the ring by splitting some long paths into
    # two segments. Each split uses an unmarked chord to rejoin the pieces.
    splits = max(0, short_count - long_count)
    spare = (s + 1) * long_count - 2 * splits - s * short_count
    if short_count < 0 or splits > long_count or spare < 0:
        return None

    for _ in range(max_tries):
        G = nx.cycle_graph(N)
        unmarked = []
        short, long, heads, tails = [], [], [], []
        # Each entry specifies a ring segment and where to put its first
        # vertex. Only heads and tails require an unmarked chord.
        segments = ([(s + 1, long)] * (long_count - splits)
                    + [(1, heads)] * splits + [(s, tails)] * splits)
        random.shuffle(segments)
        start = 0
        for i, (size, endpoints) in enumerate(segments):
            if i < short_count:
                short.extend(range(start, start + s))
                unmarked.extend((u, u + 1) for u in range(start, start + s - 1))
                start += s
            endpoints.append(start)
            long.extend(range(start + 1, start + size))
            unmarked.extend((u, u + 1) for u in range(start, start + size - 1))
            start += size

        for pool in (heads, tails, long, short):
            random.shuffle(pool)
        joins = _pair_chords(G, heads, tails, splits, T)
        if joins is None:
            continue
        # Reserve one long-path endpoint for each short-path vertex.
        if _pair_chords(G, long, long, spare // 2, T) is None:
            continue
        if _pair_chords(G, short, long, len(short), T) is None:
            continue
        if not has_small_nonlocal_cut(G, T):
            return G, unmarked + joins
    return None


def random_circular_cubic_graph_with_no_T_nonlocal_cut(N: int, T: int, max_iter: int = 100) -> nx.Graph | None:
    """Check at most max_iter candidates, repairing failed cuts or restarting."""
    known = known_cubic_graph(N, T + 1, circular=True)
    if known is not None:
        return known

    G = None
    for attempt in range(max_iter):
        if G is None:
            G = random_circular_graph_with_girth(N, min_girth=T + 1)
            if G is None:
                return None
        if not has_small_nonlocal_cut(G, T):
            return G
        if attempt + 1 < max_iter and not girth_non_decreasing_circular_double_edge_swap(G, nswap=1):
            G = None
    return None


if __name__ == '__main__':
    G = construct_special_marked_graph(22)
    if G is not None:
        nx.draw(G, pos=nx.circular_layout(G), with_labels=True)
        plt.show()
    else:
        print("No graph")

