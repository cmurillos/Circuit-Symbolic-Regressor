"""
Circuit model selection and parameter fitting module.

This module provides high-level functions for automatic circuit topology
selection and parameter extraction from impedance data.

Includes a branch-and-bound tree search that exploits the substring-containment
hierarchy between circuit strings to prune the topology space efficiently.
"""

import numpy as np
from collections import deque
from typing import List, Tuple, Optional
from .core import symbolic_circuit
from .generation import N_generations, mutation_matrix


# ---------------------------------------------------------------------------
# Internal helpers for the containment tree
# ---------------------------------------------------------------------------

def _build_containment_tree(circuits: List[str], M: np.ndarray):
    """
    Build a direct-children mapping from the mutation (containment) matrix.

    The mutation matrix ``M`` satisfies ``M[i,j] = 1`` iff ``circuits[i]``
    is a substring of ``circuits[j]``.  From this full reachability matrix
    we extract **direct** parent -> child edges by removing transitive
    shortcuts (if i->k and k->j then i->j is transitive, not direct).

    The circuits list is assumed to be sorted by ascending string length
    (which is the output of ``N_generations``).

    Parameters
    ----------
    circuits : list of str
        Circuit topology strings, sorted by ascending ``len(s)``.
    M : ndarray, shape (k, k)
        Containment / mutation matrix from ``mutation_matrix()``.

    Returns
    -------
    children : dict[int, list[int]]
        Mapping from parent index to list of *direct* child indices.
    roots : list[int]
        Indices of circuits with no parent (the simplest topologies).
    """
    k = len(circuits)
    lengths = [len(c) for c in circuits]

    # raw_children[i] = set of j where i is substring of j and j is longer
    raw_children = {i: set() for i in range(k)}
    for i in range(k):
        for j in range(k):
            if i != j and M[i, j] == 1 and lengths[j] > lengths[i]:
                raw_children[i].add(j)

    # Remove transitive edges: if i->k->j exists, drop i->j
    children = {i: [] for i in range(k)}
    for i in range(k):
        direct = set(raw_children[i])
        for mid in list(raw_children[i]):
            # anything reachable from mid is transitive from i
            direct -= raw_children.get(mid, set())
        children[i] = sorted(direct, key=lambda idx: lengths[idx])

    # Roots: nodes that are never a child of anything simpler
    is_child = set()
    for ch_list in children.values():
        is_child.update(ch_list)
    roots = sorted([i for i in range(k) if i not in is_child],
                   key=lambda idx: lengths[idx])

    return children, roots


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_nearest_circuit(
    t: np.ndarray,
    Z: np.ndarray,
    N: int = 3,
    fit_mode: str = 'nyquist',
    pruning_factor: float = 2.0,
    C_bounds: Tuple[float, float] = (1e-12, 1e-6),
    L_bounds: Tuple[float, float] = (1e-6, 1e-3),
    R_bounds: Tuple[float, float] = (1.0, 1000.0),
    de_kwargs: Optional[dict] = None,
    verbose: bool = False,
) -> List[List]:
    """
    Find the best-fitting circuit topology using branch-and-bound tree search.

    Instead of fitting *every* generated topology (brute force), this function
    builds a containment tree from ``mutation_matrix`` and searches level by
    level (BFS), pruning any subtree whose parent already exceeds
    ``pruning_factor * best_error``.

    Search order is from simplest to most complex circuit, so the algorithm
    can establish a tight upper bound early and aggressively skip expensive
    complex topologies.

    Parameters
    ----------
    t : ndarray, shape (m,)
        Angular frequency array [rad/s].
    Z : ndarray, shape (m,)
        Complex impedance measurements [Ohm].
    N : int, default 3
        Maximum number of component *generations* passed to ``N_generations``.
    fit_mode : {'nyquist', 'norm'}, default 'nyquist'
        Which fitting criterion to use:
        - ``'nyquist'``: minimise Re/Im residuals (CNLS in complex plane).
        - ``'norm'``:    minimise absolute |Z| residuals.
    pruning_factor : float, default 2.0
        A node is pruned when ``parent_error > pruning_factor * best_error``.
        Set to ``np.inf`` to disable pruning (equivalent to brute force).
    C_bounds, L_bounds, R_bounds : tuple of (float, float)
        Component-value search ranges forwarded to the fitter.
    de_kwargs : dict or None
        Extra keyword arguments forwarded to ``differential_evolution``
        inside the fitter.
    verbose : bool, default False
        If True, print progress for every evaluated / pruned circuit.

    Returns
    -------
    results : list of [circuit_string, optimal_params, error]
        Sorted by ascending error (best fit first).

    Notes
    -----
    Computational savings depend heavily on the data: well-behaved spectra
    that clearly match simple topologies allow aggressive pruning.  In the
    worst case the algorithm degrades gracefully to brute-force.
    """
    # 1. Generate all topologies and the containment matrix
    circuits = N_generations(N)
    M = mutation_matrix(N)
    assert len(circuits) == M.shape[0]

    # 2. Build the direct-children tree
    children, roots = _build_containment_tree(circuits, M)

    # 3. BFS with branch-and-bound
    best_error = np.inf
    results = []
    evaluated = 0
    pruned = 0

    # Queue entries: (circuit_index, parent_error)
    queue = deque()
    for r in roots:
        queue.append((r, 0.0))  # roots have "parent error" = 0

    visited = set()

    while queue:
        idx, parent_err = queue.popleft()

        if idx in visited:
            continue
        visited.add(idx)

        # Pruning: skip if parent was already much worse than best
        if best_error < np.inf and parent_err > pruning_factor * best_error:
            pruned += 1
            if verbose:
                print(f"  [pruned] {circuits[idx]}  (parent_err={parent_err:.4e} > "
                      f"{pruning_factor}*{best_error:.4e})")
            continue

        # Fit this circuit
        cir_str = circuits[idx]
        try:
            cir_obj = symbolic_circuit(cir_str)

            if fit_mode == 'norm':
                params_opt, error = cir_obj.fit_norm(
                    t, Z,
                    C_bounds=C_bounds, L_bounds=L_bounds, R_bounds=R_bounds,
                    de_kwargs=de_kwargs,
                )
            else:
                params_opt, error = cir_obj.fit_nyquist(
                    t, Z,
                    C_bounds=C_bounds, L_bounds=L_bounds, R_bounds=R_bounds,
                    de_kwargs=de_kwargs,
                )

            results.append([cir_str, params_opt, error])
            evaluated += 1

            if error < best_error:
                best_error = error

            if verbose:
                print(f"  [eval {evaluated:>4d}] {cir_str:<40s}  error={error:.4e}"
                      f"  best={best_error:.4e}")

            # Enqueue direct children with this node's error as parent_err
            for child_idx in children.get(idx, []):
                if child_idx not in visited:
                    queue.append((child_idx, error))

        except Exception as e:
            if verbose:
                print(f"  [fail] {cir_str}: {e}")
            # Still enqueue children -- a parsing failure doesn't mean
            # children are invalid (they have extra components).
            for child_idx in children.get(idx, []):
                if child_idx not in visited:
                    queue.append((child_idx, 0.0))

    if verbose:
        print(f"\nTree search complete: {evaluated} evaluated, "
              f"{pruned} pruned, {len(circuits)} total topologies.")

    return sorted(results, key=lambda x: x[2])


def find_nearest_circuit_brute(
    t: np.ndarray,
    Z: np.ndarray,
    N: int = 3,
    fit_mode: str = 'nyquist',
    C_bounds: Tuple[float, float] = (1e-12, 1e-6),
    L_bounds: Tuple[float, float] = (1e-6, 1e-3),
    R_bounds: Tuple[float, float] = (1.0, 1000.0),
    de_kwargs: Optional[dict] = None,
) -> List[List]:
    """
    Brute-force search over all topologies (no pruning).

    Kept as a fallback / reference implementation.  Equivalent to the
    original ``find_nearest_circuit`` but updated to use the new
    ``fit_norm`` / ``fit_nyquist`` methods.

    Parameters
    ----------
    t, Z, N, fit_mode, C_bounds, L_bounds, R_bounds, de_kwargs
        Same as ``find_nearest_circuit``.

    Returns
    -------
    results : list of [circuit_string, optimal_params, error]
        Sorted by ascending error.
    """
    circuits = N_generations(N)
    temp = []

    for cir in circuits:
        try:
            cir_obj = symbolic_circuit(cir)
            if fit_mode == 'norm':
                params_opt, error = cir_obj.fit_norm(
                    t, Z, C_bounds=C_bounds, L_bounds=L_bounds,
                    R_bounds=R_bounds, de_kwargs=de_kwargs)
            else:
                params_opt, error = cir_obj.fit_nyquist(
                    t, Z, C_bounds=C_bounds, L_bounds=L_bounds,
                    R_bounds=R_bounds, de_kwargs=de_kwargs)
            temp.append([cir, params_opt, error])
        except Exception as e:
            print(f'{cir}: Failed to approximate - {e}')

    return sorted(temp, key=lambda x: x[2])
