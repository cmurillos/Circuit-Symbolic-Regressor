"""
Circuit topology generation and manipulation module.

This module provides functions for generating all possible circuit topologies
with a given number of components and checking topological equivalence.
"""

import numpy as np
from typing import List, Set
from itertools import groupby, permutations, product, combinations


# Base circuit elements
_base = ['R', 'C', 'L']


def _predecessors(Z: str) -> tuple:
    """
    Extract the two sub-circuits from a composite circuit string.
    
    Parses circuit strings of the form "op(Z1,Z2)" where op is 's' or 'p',
    and returns the two sub-circuits Z1 and Z2.
    
    Parameters:
        Z (str): Circuit string (e.g., "s(R,p(L,C))")
    
    Returns:
        tuple: (Z1, Z2) where Z1 and Z2 are sub-circuit strings
            For "s(R,p(L,C))" returns ("R", "p(L,C)")
    
    Raises:
        ValueError: If no comma separator found at correct nesting level
    
    Example:
        >>> _predecessors("s(R,p(L,C))")
        ('R', 'p(L,C)')
    """
    if Z in _base:
        return Z
    
    # Find comma not inside nested parentheses
    balance = 0
    comma_index = -1
    for i, char in enumerate(Z[2:-1]):  # Skip "op(" and final ")"
        if char == '(':
            balance += 1
        elif char == ')':
            balance -= 1
        elif char == ',' and balance == 0:
            comma_index = i + 2
            break
    
    if comma_index == -1:
        raise ValueError(f"Could not find main comma in circuit string: {Z}")
    
    return Z[2:comma_index], Z[comma_index+1:-1]


def _bool_intersect(list1: List, list2: List) -> bool:
    """
    Check if two lists have any common elements.
    
    Parameters:
        list1 (List): First list
        list2 (List): Second list
    
    Returns:
        bool: True if lists share at least one element, False otherwise
    """
    return bool(set(list1) & set(list2))


def _same_class(op: str, Z: str, a: str) -> bool:
    """
    Check if two circuits belong to the same topological equivalence class.
    
    Two circuits are in the same class if they can be transformed into each other
    by commutative reordering (e.g., s(R,L) ≡ s(L,R) for series).
    
    Parameters:
        op (str): Operation type ('s' for series, 'p' for parallel)
        Z (str): First circuit string
        a (str): Second circuit string
    
    Returns:
        bool: True if circuits are topologically equivalent under commutation
    
    Example:
        >>> _same_class('s', 's(R,L)', 'L')
        True  # L is already in s(R,L)
        >>> _same_class('s', 's(R,L)', 'C')
        False  # C is not in s(R,L)
    """
    # Same base element
    if (Z == a) and (Z in _base):
        return True
    
    # Different base elements
    elif (Z in _base) and (a in _base) and (Z != a):
        return False
    
    # Check if 'a' is a direct child of Z with same operation
    Z_11, Z_12 = _predecessors(Z)
    if (op == Z[0]) and ((Z_11 == a) or (Z_12 == a)) and (a in _base):
        return True
    
    # Check if both are composite with same operation and overlapping children
    elif _predecessors(a) != '' and a not in _base:
        a_11, a_12 = _predecessors(a)
        if (op == a[0] == Z[0]) and _bool_intersect([Z_11, Z_12], [a_11, a_12]):
            return True
        else:
            return False
    else:
        return False


def permutaciones(cir: str) -> List[str]:
    """
    Generate all topologically equivalent permutations of a circuit.
    
    For circuits with commutative operations (series/parallel), generates all
    equivalent orderings. For example, s(R,s(L,C)) can be written as s(s(R,L),C).
    
    Parameters:
        cir (str): Circuit string (e.g., "s(R,p(L,C))")
    
    Returns:
        List[str]: All topologically equivalent circuit strings
    
    Algorithm:
        1. Extract operation pattern and component sequence
        2. Generate permutations of commutative segments
        3. Reconstruct circuit strings with proper parentheses
    
    Example:
        >>> permutaciones("s(R,L)")
        ['s(R,L)', 's(L,R)']
    """
    cir = cir.replace('(', '').replace(')', '').replace(',', '')
    m, n = len(cir), int(len(cir)/2)
    
    # Split into operation pattern and component values
    patron, valores = cir[:n] + cir[n-1], cir[n:m][::-1]
    
    # Group consecutive identical operations
    it_valores = iter(valores)
    segmentos = ["".join(next(it_valores) for _ in range(len(list(g))))
                 for _, g in groupby(patron)]
    
    # Generate permutations for each segment
    permutaciones_list = [set("".join(p) for p in permutations(seg)) for seg in segmentos]
    permutaciones_list = [patron[:-1] + ("".join(comb))[::-1] for comb in product(*permutaciones_list)]
    
    # Reconstruct circuit strings with parentheses
    for i in range(len(permutaciones_list)):
        permutaciones_list[i] = permutaciones_list[i].replace('s', 's(').replace('p', 'p(').replace('R', 'R),').replace('L', 'L),').replace('C', 'C),')
        permutaciones_list[i] = (permutaciones_list[i].replace('(R)', '(R').replace('(L)', '(L').replace('(C)', '(C'))[:-1]
    
    return permutaciones_list


def G_next(G: List[str], mix=False) -> List[str]:
    """
    Generate next generation of circuits by adding one component.
    
    Takes a list of circuits with n components and generates all topologically
    distinct circuits with n+1 components by adding R, L, or C in series or parallel.
    
    Parameters:
        G (List[str]): Current generation of circuit strings
    
    Returns:
        List[str]: Next generation with one additional component
            Only includes topologically distinct circuits (no duplicates)
    
    Algorithm:
        For each circuit in G and each base element {R,L,C}:
        1. Try series combination: s(circuit, element)
        2. Try parallel combination: p(circuit, element)
        3. Skip if topologically equivalent to existing circuit
        4. Skip if any permutation already in result set
    
    Example:
        >>> G_next(['R'])
        ['s(R,C)', 'p(R,C)', 's(R,L)', 'p(R,L)']
    """
    G_next_list = []
    for cir in G:
        for elem in _base:
            cir_serie = 's(' + cir + ',' + elem + ')'
            cir_paralelo = 'p(' + cir + ',' + elem + ')'
            
            # Add series if not in same class and not a permutation of existing
            if (not _same_class('s', cir, elem)) and set(G_next_list).isdisjoint(permutaciones(cir_serie)):
                G_next_list += [cir_serie]
            
            # Add parallel if not in same class and not a permutation of existing
            if (not _same_class('p', cir, elem)) and set(G_next_list).isdisjoint(permutaciones(cir_paralelo)):
                G_next_list += [cir_paralelo]
    
    if not mix: return G_next_list

    G_next_mix = G_next_list.copy()
    for cir_1, cir_2 in combinations(G_next_list, 2):
      Z11, Z12 = _predecessors(cir_1)
      Z21, Z22 = _predecessors(cir_2)
      op1 = cir_1[0]
      op2 = cir_2[0]
  
      if not ((op1 == op2 == 's') and (Z11 == Z21 or Z11 == Z22 or Z12 == Z21 or Z12 == Z22)): 
        G_next_mix += ['s(' + cir_1 + ',' + cir_2 + ')']
      if not ((op1 == op2 == 'p') and (Z11 == Z21 or Z11 == Z22 or Z12 == Z21 or Z12 == Z22)): 
        G_next_mix += ['p(' + cir_1 + ',' + cir_2 + ')']
    return G_next_mix


def N_generations(N: int, mix=False) -> List[str]:
    """
    Generate all topologically distinct circuits up to N components.
    
    Systematically constructs all possible RLC circuit topologies by iteratively
    adding components. Uses equivalence class checking to avoid duplicates.
    
    Parameters:
        N (int): Number of components (must be ≥ 1)
            N=1: Single elements {R, L, C}
            N=2: Two-element combinations
            N≥3: Recursive generation
    
    Returns:
        List[str]: All distinct circuit topologies with ≤N components
            Ordered by generation (1-component, 2-component, ..., N-component)
    
    Complexity:
        The number of circuits grows exponentially with N:
        - N=1: 3 circuits
        - N=2: 6 circuits  
        - N=3: 367 circuits
        - N=4: 4080401 circuits
    
    Example:
        >>> circuits = N_generations(2)
        >>> print(len(circuits))
        9  # 3 single elements + 6 two-element combinations
        >>> 's(R,L)' in circuits
        True
    """
    temp = [['R', 'C', 'L']]
    
    if N == 1:
        return ['s(R,C)', 'p(R,C)', 's(R,L)', 'p(R,L)', 's(C,L)', 'p(C,L)']
    elif N > 1:
        temp.append(['s(R,C)', 'p(R,C)', 's(R,L)', 'p(R,L)', 's(C,L)', 'p(C,L)'])
    
    # Generate subsequent generations
    for _ in range(1, N):
        temp.append(G_next(temp[-1]))
    
    # Flatten all generations into single list
    N_gen = []
    for gen in temp:
        N_gen += gen
    
    for cir in gen: 
      num_s = cir.count('s')
      num_p = cir.count('p')
      if (num_s==0 and num_p>2) or (num_p==0 and num_s>2): 
        N_gen.remove(cir)
    return sorted(N_gen, key=lambda s: (len(s), s))

def mutation_matrix(N, mix=False):
    """
    Generate a mutation matrix representing a directed graph based on substring 
    relationships between circuits.

    Parameters
    ----------
    N : int
        Number of generations to produce through N_generations().
    mix : bool, optional
        Controls whether mixing is applied in the generation process.

    Returns
    -------
    numpy.ndarray
        A k x k adjacency matrix M, where k is the number of generated circuits.
        M[i, j] = 1 if circuit i is a substring of circuit j, otherwise 0.
    """

    # Generate a list of circuit strings
    circuits = N_generations(N, mix)

    # Actual number of circuits
    k = len(circuits)

    # Initialize a k x k matrix with zeros
    M = np.zeros((k, k))

    # Fill the matrix: M[i, j] = 1 when circuits[i] is contained within circuits[j]
    for i in range(k):
        for j in range(k):
            if circuits[i] in circuits[j]:
                M[i, j] = 1
            else:
                M[i, j] = 0

    return M
