"""
Circuit model selection and parameter fitting module.

This module provides high-level functions for automatic circuit topology
selection and parameter extraction from impedance data.
"""

import numpy as np
from typing import List, Tuple
from .core import symbolic_circuit
from .generation import N_generations


def find_nearest_circuit(t: np.ndarray,
                         Z: np.ndarray,
                         N: int = 3,
                         tol: float = 0.01,
                         C_bounds: Tuple[float, float] = (1e-12, 1e-6),
                         L_bounds: Tuple[float, float] = (1e-6, 1e-3),
                         R_bounds: Tuple[float, float] = (1.0, 1000.0)) -> List[List]:
    """
    Find best-fitting circuit topology from all possible N-component circuits.
    
    This function performs exhaustive search over all topologically distinct
    circuits with up to N components, fitting each to the data and ranking
    by approximation error.
    
    Parameters:
        t (np.ndarray): Angular frequency array [rad/s], shape (m,)
        Z (np.ndarray): Complex impedance measurements [Ω], shape (m,)
        N (int): Maximum number of components to consider (default: 3)
            Warning: Computational cost grows exponentially with N
            - N=2: ~6 circuits
            - N=3: ~20 circuits  
            - N=4: ~60 circuits
            - N=5: ~200 circuits
        tol (float): Convergence tolerance for optimization (default: 0.01)
        C_bounds (Tuple[float, float]): Capacitance search range [F] (default: 1pF to 1µF)
        L_bounds (Tuple[float, float]): Inductance search range [H] (default: 1µH to 1mH)
        R_bounds (Tuple[float, float]): Resistance search range [Ω] (default: 1Ω to 1kΩ)
    
    Returns:
        List[List]: Sorted list of [circuit_string, optimal_params, error]
            Sorted by ascending error (best fit first)
            - circuit_string (str): Circuit topology (e.g., "s(R,p(L,C))")
            - optimal_params (np.ndarray): Fitted component values
            - error (float): Supremum norm error ||Z_exp - Z_model||_∞
    
    Raises:
        Warning: Prints message for circuits that fail to converge
    
    Algorithm:
        1. Generate all topologically distinct circuits with ≤N components
        2. For each circuit:
           a. Create symbolic_circuit object
           b. Fit parameters using global optimization
           c. Record circuit, parameters, and error
        3. Sort results by error (ascending)
        4. Return ranked list
    
    Computational Cost:
        - Time: O(n_circuits × n_params × n_frequencies × n_iterations)
        - Memory: O(n_circuits × n_params)
        - Typical runtime: seconds (N=3) to minutes (N=4) to hours (N=5)
    
    Example:
        >>> # Measure impedance of unknown circuit
        >>> frequencies = np.logspace(0, 6, 100)  # 1 Hz to 1 MHz
        >>> impedances = measure_impedance(frequencies)
        >>> 
        >>> # Find best 3-component model
        >>> results = find_nearest_circuit(2*np.pi*frequencies, impedances, N=3)
        >>> 
        >>> # Display top 3 candidates
        >>> for i, (circuit, params, error) in enumerate(results[:3]):
        >>>     print(f"{i+1}. {circuit}: error = {error:.2e}")
        >>>     print(f"   Parameters: {params}")
        1. s(R,p(L,C)): error = 1.23e-02
           Parameters: [100.5, 0.001, 1e-06]
        2. p(s(R,L),C): error = 1.45e-02
           Parameters: [98.2, 0.0012, 9.8e-07]
        3. s(s(R,L),C): error = 2.31e-02
           Parameters: [95.1, 0.0015, 1.1e-06]
    
    Notes:
        - Failed fits are printed but not included in results
        - Consider preprocessing data with select_train_data() first
        - For N≥4, consider parallel processing or GPU acceleration
        - Bounds should be set based on expected component ranges
    """
    circuits = N_generations(N)
    temp = []
    
    for cir in circuits:
        try:
            cir_obj = symbolic_circuit(cir)
            params_opt, error = cir_obj.fit(t, Z, 
                                           C_bounds=C_bounds, 
                                           L_bounds=L_bounds, 
                                           R_bounds=R_bounds)
            temp.append([cir, params_opt, error])
        except Exception as e:
            print(f'{cir}: Failed to approximate - {str(e)}')
    
    # Sort by error (ascending)
    return sorted(temp, key=lambda x: x[2])
