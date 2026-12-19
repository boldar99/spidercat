from __future__ import annotations

import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

from joblib import cpu_count, delayed, Parallel
import networkx as nx
import numpy as np
import stim

from spidercat.circuit_extraction import unflagged_cat, one_flagged_cat, \
    cat_state_6, extract_circuit_rooted
from spidercat.draw import draw_spanning_forest_solution
from spidercat.graphs_amsterdam import construct_prime_inverse_graph, construct_special_marked_graph
from spidercat.graphs_circular import (
    circular_graph_with_unmarked_paths,
    random_circular_cubic_graph_with_no_T_nonlocal_cut,
)
from spidercat.graphs_random import generate_3regular_graph_with_no_nonlocal_t_cut
from spidercat.nonlocal_cut import has_small_nonlocal_cut
from spidercat.markings import GraphMarker
from spidercat.markings import find_marking_property_violation
from spidercat.spanning_tree import build_trivial_spanning_forest, build_min_diameter_spanning_tree, \
    match_forest_leaves_to_marked_edges, find_min_height_roots
from spidercat.utils import graph_exists_with_girth, load_solution_triplet, get_assets_dir
from spidercat.verify import verify_preparation

cwd = Path(__file__).parent


def init_circuits_folder():
    (get_assets_dir() / "circuits").mkdir(parents=True, exist_ok=True)
    (get_assets_dir() / "circuits_data").mkdir(parents=True, exist_ok=True)


def save_stim_circuit(circuit: stim.Circuit, t: int, n: int, p: int):
    file_name = get_assets_dir() / "circuits" / f"cat_state_t{t}_n{n}_p{p}.stim"
    with open(file_name, "w") as f:
        circuit.to_file(f)


def save_stim_circuit_data(G: nx.Graph, H: nx.Graph, M: dict[tuple[int, int], int], matching, t: int, n: int,
                           p: int):
    file_name = get_assets_dir() / "circuits_data" / f"cat_state_t{t}_n{n}_p{p}.json"
    with open(file_name, "w") as f:
        M_inv = defaultdict(list)
        for k, v in M.items():
            M_inv[v].append(k)
        json.dump(
            {"G.edges": list(G.edges()), "M_inv": dict(M_inv), "forest": list(H.edges()), "matching": matching, "t": t,
             "n": n, "p": p},
            f,
        )


def density_lower_bound(t):
    with warnings.catch_warnings(action="ignore"):
        return np.where(
            t == 1, np.inf,
            (
                    np.ceil((t + 3) / 2)
                    * np.floor((t + 3) / 2)
            )
            /
            (
                    np.ceil((t + 3) / 2)
                    * np.floor((t + 3) / 2)
                    +
                    np.ceil((t - 3) / 2)
                    * np.floor((t + 3) / 2)
                    +
                    np.floor((t - 3) / 2)
                    * np.ceil((t + 3) / 2)
            )
        )


def minimum_E_and_V(n, t):
    density = density_lower_bound(t)
    E_nec = np.ceil(n / density).astype(int)
    remainder = E_nec % 3
    adjustment = (3 - remainder) % 3
    E_final = E_nec + adjustment
    V_final = (2 * E_final) // 3
    return E_final.tolist(), V_final.tolist()


def minimum_number_of_flags(n, t, p=1):
    t_alt = np.floor(n / 2) - 1
    t = np.where(t < t_alt, t, t_alt)
    E, N = minimum_E_and_V(n, t)
    return (np.ceil(E - N + 2).astype(int) - 2 + p).tolist()


def cat_state_FT_circular(
        num_marks, num_vertices, T, ps, max_iter_graph=100_000, max_new_graphs=25
) -> tuple[nx.Graph, dict[int, nx.Graph], dict] | None:
    for attempt in range(max_new_graphs):
        # Try constructing a compatible marking before solving on arbitrary graphs.
        candidate = None
        if attempt == 0 and T in (4, 6, 8):
            candidate = circular_graph_with_unmarked_paths(num_vertices, num_marks, T, min(max_iter_graph, 100))
        if candidate is not None:
            G, hint = candidate
        else:
            G = random_circular_cubic_graph_with_no_T_nonlocal_cut(num_vertices, T, max_iter=max_iter_graph)
            if G is None:
                continue
            hint = None

        marker = GraphMarker(G, num_marks=num_marks)
        marks = marker.find_solution(T, unmarked_hint=hint)
        if marks is not None:
            break
    else:
        return None

    forest = build_trivial_spanning_forest(G, marks)
    spacing_trees = {p: build_min_diameter_spanning_tree(G, forest, marks, p) for p in ps}

    return G, spacing_trees, marks


def cat_state_FT_random(
        n, N, T, ps, max_iter_graph=100_000, max_new_graphs=100
) -> tuple[nx.Graph, dict[int, nx.Graph], dict] | None:
    for _ in range(max_new_graphs):
        G = generate_3regular_graph_with_no_nonlocal_t_cut(N, T, max_iter=max_iter_graph)
        if G is None or has_small_nonlocal_cut(G, T):
            return None

        marker = GraphMarker(G, num_marks=n)
        marks = marker.find_solution(T)
        if marks is not None:
            break
    else:
        return None

    forest = build_trivial_spanning_forest(G, marks)
    spacing_trees = {p: build_min_diameter_spanning_tree(G, forest, marks, p) for p in ps}

    return G, spacing_trees, marks


def cat_state_FT_spectial(n, ps):
    G = construct_special_marked_graph(n)
    if G is None:
        return None
    marks = {(i, i + 1): 1 for i in range(n)}
    marks[(0, 2 * n - 1)] = 1

    forest = build_trivial_spanning_forest(G, marks)
    spacing_trees = {p: build_min_diameter_spanning_tree(G, forest, marks, p) for p in ps}

    return G, spacing_trees, marks


def cat_state_FT_prime_inverse(n, ps):
    G, marks = construct_prime_inverse_graph(n)
    if G is None:
        return None

    forest = build_trivial_spanning_forest(G, marks)
    spacing_trees = {p: build_min_diameter_spanning_tree(G, forest, marks, p) for p in ps}

    return G, spacing_trees, marks


def cat_state_FT(
        n, t, ps, run_verification=False, replace=False
) -> dict[int, stim.Circuit]:
    t_alt = (np.floor(n / 2) - 1).astype(int)
    T = min(t, t_alt)

    if n < 1:
        raise ValueError
    if n <= 6 or T == 1:
        if n <= 3:
            circuit = unflagged_cat(n)
        elif n <= 5 or T == 1:
            circuit = one_flagged_cat(n)
        else:
            circuit = cat_state_6()
        if run_verification and n >= 3:
            verify_preparation(circuit, n, t)
        return {1: circuit}

    E, N = minimum_E_and_V(n, T)

    # Check the target order before reusing metadata from a larger graph.
    if t != math.inf and not graph_exists_with_girth(N, T + 1):
        return {}
    if not replace and (get_assets_dir() / "circuits_data" / f"cat_state_t{t}_n{n}_p1.json").is_file():
        G, _, M, _ = load_solution_triplet(n, t, 1)
        forest = build_trivial_spanning_forest(G, M)
        spacing_trees = {p: build_min_diameter_spanning_tree(G, forest, M, p) for p in ps}
        solution_triplet = G, spacing_trees, M
    elif t == math.inf:
        solution_triplet = cat_state_FT_prime_inverse(n * 2 + 3, ps)
    else:
        # High-girth searches can exhaust a full LCF budget on every restart.
        # Bound both loops and keep the cycle needed by the odd-T construction.
        attempts, iterations = (4, 4) if T >= 9 else (100, 1_000)
        solution_triplet = cat_state_FT_circular(n, N, T, ps, max_new_graphs=attempts, max_iter_graph=iterations)
        if solution_triplet is None and T < 9:
            solution_triplet = cat_state_FT_random(n, N, T, ps, max_new_graphs=500)
    if solution_triplet is None:
        return {}

    G, forests, M = solution_triplet
    if sum(M.values()) != n:
        return {}
    if run_verification and any(p != 1 for p in forests):
        violations = find_marking_property_violation(G, M, T)

        if violations is not None:
            print("Edges:", G.edges())
            print("H-path:", forests)
            print("Marks:", M)
            print("Violations:", violations)
            print("pos =", nx.circular_layout(G))

            draw_spanning_forest_solution(G, next(iter(forests.values())), M)
            raise AssertionError

    circs = {}
    for p, H in forests.items():
        matchings = match_forest_leaves_to_marked_edges(G, H, M)
        roots = find_min_height_roots(H)
        circs[p] = extract_circuit_rooted(G, H, roots, M, matchings, verbose=False)
        if run_verification and p == 1:
            verify_preparation(circs[p], n, t)
        save_stim_circuit_data(G, H, M, matchings, t, n, p)

    return circs


def process_cell(n, t, ps, replace=False, run_verification=False):
    # Check if file exists
    all_exists = True
    for p in ps:
        all_exists = all_exists and (
            get_assets_dir() / "circuits" / f"cat_state_t{t}_n{n}_p{p}.stim"
        ).is_file()
    if not replace and all_exists:
        if run_verification and 1 in ps:
            path = get_assets_dir() / "circuits" / f"cat_state_t{t}_n{n}_p1.stim"
            verify_preparation(stim.Circuit.from_file(path), n, t)
        return " X "

    # Generate circuit
    circs = cat_state_FT(n, t, ps, run_verification=run_verification, replace=replace)

    # Handle failure to generate
    if not circs:
        return " - "

    # Check flags
    num_flags = circs[ps[0]].num_qubits - n
    if num_flags != minimum_number_of_flags(n, t, ps[0]):
        # print(f'{n=}, {t=}, {p=}')
        # print("num_flags != minimum_number_of_flags(n, t, p)")
        # print("num_flags =", num_flags)
        # print("minimum_number_of_flags(n, t, p) =", minimum_number_of_flags(n, t, p))
        # print(circ.diagram("timeline-text"))
        # assert False
        return " ? "

    # Save and format success output
    # Matches original logic: 2 digits or space+digit, followed by space
    for p, circ in circs.items():
        save_stim_circuit(circ, t, n, p)
    return f"{num_flags:>2} "

    # ---------------------------------------------------------


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Check p=1 preparations, including cached files")
    args = parser.parse_args()
    start_time = time.time()

    init_circuits_folder()

    PS = (1,)
    N = 100
    TS = [4, 5, 6, 7, 8, 9, 10, 11]

    print("Generating cat-state preparation circuits with optimal number of flags for given n and t")
    print()

    print("Number of flags for given n and t:")
    print()

    ns = range(3, N + 1)

    print('t\\n  |', end=' ')
    for f in ns:
        print(f if f > 9 else f' {f}', end=' ')
    print()
    print("-" * 3 * (len(ns) + 2))

    workers = min(len(ns), cpu_count(only_physical_cores=True))
    for t in TS:
        print(f"t={t:<2} |", end=' ', flush=True)

        # Dispatch individually because search times vary widely. Yield in column order.
        results_generator = Parallel(
            n_jobs=workers, batch_size=1, max_nbytes=None, return_as="generator"
        )(delayed(process_cell)(n, t, PS, replace=False, run_verification=args.verify) for n in ns)
        for cell_str in results_generator:
            print(cell_str, end='', flush=True)
        print()
    print()
    print(f"Files saved to: {get_assets_dir()}/circuits")
    print()
    print("--- %s seconds ---" % (time.time() - start_time))
