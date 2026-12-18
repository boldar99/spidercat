import random

import matplotlib.pyplot as plt
import networkx as nx

from spidercat.nonlocal_cut import has_small_nonlocal_cut
from spidercat.utils import graph_exists_with_girth


# https://github.com/sagemath/sage/blob/develop/src/sage/graphs/generators/smallgraphs.py#L837-L843
_BALABAN_10_LCF = (
    -9, -25, -19, 29, 13, 35, -13, -29, 19, 25, 9, -29, 29, 17,
    33, 21, 9, -13, -31, -9, 25, 17, 9, -31, 27, -9, 17, -19,
    -29, 27, -17, -9, -29, 33, -25, 25, -21, 17, -17, 29, 35, -29,
    17, -17, 21, -25, 25, -33, 29, 9, 17, -27, 29, 19, -17, 9,
    -27, 31, -9, -17, -25, 9, 31, 13, -9, -21, -33, -17, -29, 29,
)

# https://mathworld.wolfram.com/Balaban11-Cage.html
_BALABAN_11_LCF = (
    44, 26, -47, -15, 35, -39, 11, -27, 38, -37, 43, 14, 28, 51,
    -29, -16, 41, -11, -26, 15, 22, -51, -35, 36, 52, -14, -33, -26,
    -46, 52, 26, 16, 43, 33, -15, 17, -53, 23, -42, -35, -28, 30,
    -22, 45, -44, 16, -38, -16, 50, -55, 20, 28, -17, -43, 47, 34,
    -26, -41, 11, -36, -23, -16, 41, 17, -51, 26, -33, 47, 17, -11,
    -20, -30, 21, 29, 36, -43, -52, 10, 39, -28, -17, -52, 51, 26,
    37, -17, 10, -10, -45, -34, 17, -26, 27, -21, 46, 53, -10, 29,
    -50, 35, 15, -47, -29, -41, 26, 33, 55, -17, 42, -26, -36, 16,
)

# https://mathworld.wolfram.com/Tutte12-Cage.html
_TUTTE_12_LCF = (
    17, 27, -13, -59, -35, 35, -11, 13, -53, 53, -27, 21, 57, 11,
    -21, -57, 59, -17,
)


def generate_3_regular_high_girth(n, target_girth, max_tries=100):
    """
    Generates a 3-regular graph with a minimum specified girth.
    Uses a greedy edge-addition approach with restarts.
    """
    if not graph_exists_with_girth(n, target_girth):
        return None

    for attempt in range(max_tries):
        G = nx.Graph()
        G.add_nodes_from(range(n))

        # 1. Start with a Hamiltonian Cycle (Degree 2)
        # This guarantees connectivity and an initial girth of n
        nodes = list(range(n))
        random.shuffle(nodes)
        for i in range(n):
            G.add_edge(nodes[i], nodes[(i + 1) % n])

        # 2. Add the "Chords" to reach Degree 3
        unmet_nodes = list(range(n))
        random.shuffle(unmet_nodes)

        success = True
        while unmet_nodes:
            u = unmet_nodes.pop()

            # Potential candidates are other nodes that still need an edge
            # and are NOT currently neighbors of u
            candidates = [v for v in unmet_nodes if not G.has_edge(u, v)]
            random.shuffle(candidates)

            edge_added = False
            for v in candidates:
                # Optimized check: Is distance < target_girth - 1?
                try:
                    # We only care if there is a SHORT path
                    dist = nx.shortest_path_length(G, source=u, target=v)
                except nx.NetworkXNoPath:
                    dist = float('inf')

                if dist >= target_girth - 1:
                    G.add_edge(u, v)
                    # If v still needs an edge, it stays in unmet_nodes
                    # otherwise it was already popped or we remove it now
                    if G.degree(v) == 3:
                        unmet_nodes.remove(v)
                    edge_added = True
                    break

            if not edge_added:
                success = False
                break  # Failed this attempt, restart loop

        if success:
            return G

    return None


def generate_3regular_graph_with_no_nonlocal_t_cut(N, T, max_iter=10_000):
    """
    Constructs a 3-regular graph with no non-local cuts of size <= T.
    Return a known graph when available, otherwise use hill climbing on
    girth and algebraic connectivity.
    """
    target_girth = T + 1
    if N <= 2: return None
    if not graph_exists_with_girth(N, target_girth):
        return None
    if target_girth <= 5 and N == 10:
        return nx.generators.petersen_graph()
    if target_girth <= 6 and N == 14:
        return nx.generators.heawood_graph()
    if target_girth <= 6 and N == 18:
        return nx.generators.pappus_graph()
    if target_girth <= 7 and N == 24:
        return nx.LCF_graph(24, [-12, 7, -7], 8)  # McGee graph
    if target_girth <= 8 and N == 30:
        return nx.LCF_graph(30, [-13, -9, 7, -7, 9, 13], 5)  # Tutte–Coxeter graph
    if target_girth <= 10 and N == 70:
        return nx.LCF_graph(70, _BALABAN_10_LCF, 1)
    if target_girth <= 11 and N == 112:
        return nx.LCF_graph(112, _BALABAN_11_LCF, 1)
    if target_girth <= 12 and N == 126:
        return nx.LCF_graph(126, _TUTTE_12_LCF, 7)

    G = generate_3_regular_high_girth(N, target_girth, max_tries=max_iter)
    if G is None:
        G = nx.random_regular_graph(3, N)
    girth = nx.girth(G)
    lambda_curr = nx.algebraic_connectivity(G, method='lanczos', tol=1e-4)

    lambda_threshold = 10 / 3 * T / N

    for i in range(max_iter):
        if girth > T and lambda_curr >= lambda_threshold:
            if not has_small_nonlocal_cut(G, T):
                return G
        try:
            G_new = G.copy()
            nx.connected_double_edge_swap(G_new, nswap=2)
            new_girth = nx.girth(G_new)

            if new_girth >= girth and girth <= T:
                G = G_new
                girth = new_girth
                continue
            if new_girth < girth:
                continue

            if girth > T:
                lambda_curr = nx.algebraic_connectivity(G, tol=1e-3)
                lambda_new = nx.algebraic_connectivity(G_new, tol=1e-3)

                if lambda_new > lambda_curr:
                    lambda_curr = lambda_new
                    G = G_new

        except nx.NetworkXError:
            continue

    if has_small_nonlocal_cut(G, T):
        return None
    else:
        return G


if __name__ == "__main__":
    G = generate_3regular_graph_with_no_nonlocal_t_cut(40, 7)
    if G is not None:
        nx.draw(G)
        plt.show()
        print("Found suitable graph")
    else:
        print("No graph found")
