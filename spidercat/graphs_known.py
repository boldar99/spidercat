"""Cubic graphs with verified non-local cut thresholds."""

import networkx as nx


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


def known_cubic_graph(N: int, target_girth: int, *, circular: bool = False) -> nx.Graph | None:
    """Return a fresh graph with no non-local cut smaller than target_girth.

    Circular graphs must contain the cycle 0, 1, ..., N-1, 0.
    """
    # The Petersen graph has no Hamiltonian cycle.
    if N == 10 and target_girth <= 5 and not circular:
        return nx.generators.petersen_graph()
    if target_girth <= 6 and N == 14:
        return nx.generators.heawood_graph()
    if target_girth <= 6 and N == 18:
        return nx.generators.pappus_graph()
    if target_girth <= 7 and N == 24:
        return nx.LCF_graph(24, [-12, 7, -7], 8)  # McGee graph
    if target_girth == 7 and N == 30:
        # The Tutte–Coxeter graph cannot accommodate 27 marks at T=6.
        # Use the girth-seven witness from cat_state_t6_n27_p1 instead.
        return nx.LCF_graph(30, [
            -14, 7, -9, 11, -7, 12, -12, 13, -7, -13, 8, 11, -13, 12, -11,
            6, 14, -12, -8, 9, -13, -6, -11, 9, 12, -12, 13, 7, -9, 13,
        ], 1)
    if target_girth <= 8 and N == 30:
        return nx.LCF_graph(30, [-13, -9, 7, -7, 9, 13], 5)  # Tutte–Coxeter graph
    if target_girth == 8 and N == 34:
        # LCF found by the circular search. There is only one such graph up to isomorphism.
        return nx.LCF_graph(34, [
            -13, -9, 15, 9, -9, 15, -15, 9, -9, -15, 9, 13, -9, -15, 13, 7, -9,
            -15, 13, -9, -15, 13, -7, 7, -13, 15, 9, -13, 15, 9, -7, -13, 15, 9,
        ], 1)
    if target_girth <= 10 and N == 70:
        return nx.LCF_graph(70, _BALABAN_10_LCF, 1)
    if target_girth <= 11 and N == 112:
        return nx.LCF_graph(112, _BALABAN_11_LCF, 1)
    if target_girth <= 12 and N == 126:
        return nx.LCF_graph(126, _TUTTE_12_LCF, 7)
    if target_girth == 11 and N == 140:
        # Periodic LCF search, verified for T=10 and 100 marks.
        return nx.LCF_graph(140, [-13, 38, -28, -37, 28, -57, 37, 13, 57, -38], 14)
    return None
