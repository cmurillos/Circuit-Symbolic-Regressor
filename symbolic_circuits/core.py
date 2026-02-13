"""
Core symbolic circuit analysis module.

This module contains the main symbolic_circuit class for parsing circuit topologies
and generating symbolic impedance expressions using SymPy.
"""

import numpy as np
import sympy as sp
import re
from typing import List, Tuple, Callable, Union


class symbolic_circuit:
    """
    Symbolic analysis of electrical circuits with RLC components.
    
    This class parses circuit topology strings and generates symbolic impedance
    expressions Z(ω) as rational functions. It supports series (s) and parallel (p)
    combinations of resistors (R), inductors (L), and capacitors (C).
    
    Attributes:
        circuit (str): Circuit topology string (e.g., "s(R,p(L,C))")
        complex_expression (sp.Expr): Symbolic impedance Z(ω) = Re(Z) + j·Im(Z)
        coefitients_expression (Tuple[List, List]): Numerator and denominator coefficient vectors
        coefitients_prime_expression (Tuple[List, List]): Derivative coefficient vectors
        rational_expression (Callable): Optimized numerical evaluation function
        rational_prime_expression (Callable): Optimized derivative evaluation function
    
    Example:
        >>> circuit = symbolic_circuit("s(R,p(L,C))")
        >>> Z_values = circuit.rational_expression([100, 1e-3, 1e-6], frequencies)
    """
    
    def __init__(self, circuit: str):
        """
        Initialize symbolic circuit analyzer.
        
        Parameters:
            circuit (str): Circuit topology string using notation:
                - 'R', 'L', 'C': resistor, inductor, capacitor
                - 's(Z1,Z2)': series combination
                - 'p(Z1,Z2)': parallel combination
                Example: "s(R,p(L,C))" represents R in series with parallel LC
        
        Returns:
            None: Initializes all symbolic expressions and numerical functions
        """
        self.circuit = circuit
        self.complex_expression = self._parse_circuit()
        self.coefitients_expression = self._coef_vectors(self.complex_expression)
        self.coefitients_prime_expression = self._prime_coef_vertors(*self.coefitients_expression)
        self.rational_expression = self._rational_func(*self.coefitients_expression)
        self.rational_prime_expression = self._rational_func(*self.coefitients_prime_expression)

    def _parse_circuit(self) -> sp.Expr:
        """
        Parse circuit topology string into symbolic impedance expression.
        
        This method converts the circuit string into a SymPy expression representing
        the complex impedance Z(ω) = Re(Z) + j·Im(Z), where:
        - Z_R = R (resistor)
        - Z_L = jωL (inductor)
        - Z_C = 1/(jωC) (capacitor)
        - Series: Z_s = Z1 + Z2
        - Parallel: Z_p = (Z1·Z2)/(Z1+Z2)
        
        Parameters:
            None: Uses self.circuit
        
        Returns:
            sp.Expr: Symbolic expression Z(ω) with real and imaginary parts separated
                Format: A(ω) + j·B(ω) where A, B are real polynomials in ω
        """
        w_sym = sp.symbols('w', positive=True, real=True)
        counters = {'R': 0, 'L': 0, 'C': 0}
        symbols = {}

        class Impedance:
            """Wrapper class for impedance arithmetic operations."""
            
            def __init__(self, expr: sp.Expr):
                """
                Parameters:
                    expr (sp.Expr): SymPy expression for impedance
                """
                self.expr = sp.sympify(expr)

            def __add__(self, other) -> 'Impedance':
                """Series combination: Z_total = Z1 + Z2"""
                return Impedance(self.expr + (other.expr if isinstance(other, Impedance) else other))
            
            def __radd__(self, other) -> 'Impedance':
                return Impedance(other + self.expr)
            
            def __mul__(self, other) -> 'Impedance':
                """Multiplication for parallel formula numerator"""
                return Impedance(self.expr * (other.expr if isinstance(other, Impedance) else other))
            
            def __rmul__(self, other) -> 'Impedance':
                return Impedance(other * self.expr)
            
            def __truediv__(self, other) -> 'Impedance':
                """Division for parallel formula"""
                return Impedance(self.expr / (other.expr if isinstance(other, Impedance) else other))
            
            def __rtruediv__(self, other) -> 'Impedance':
                return Impedance(other / self.expr)
            
            def as_expr(self) -> sp.Expr:
                """Extract SymPy expression."""
                return self.expr

        def R_func() -> Impedance:
            """
            Create resistor impedance.
            
            Returns:
                Impedance: Z_R = R (frequency-independent real impedance)
            """
            counters['R'] += 1
            sym_name = f'R{counters["R"]}'
            sym = sp.symbols(sym_name, positive=True, real=True)
            symbols[sym_name] = sym
            return Impedance(sym)

        def L_func() -> Impedance:
            """
            Create inductor impedance.
            
            Returns:
                Impedance: Z_L = jωL (purely imaginary, frequency-dependent)
            """
            counters['L'] += 1
            sym_name = f'L{counters["L"]}'
            sym = sp.symbols(sym_name, positive=True, real=True)
            symbols[sym_name] = sym
            return Impedance(sp.I * w_sym * sym)

        def C_func() -> Impedance:
            """
            Create capacitor impedance.
            
            Returns:
                Impedance: Z_C = 1/(jωC) = -j/(ωC) (purely imaginary, frequency-dependent)
            """
            counters['C'] += 1
            sym_name = f'C{counters["C"]}'
            sym = sp.symbols(sym_name, positive=True, real=True)
            symbols[sym_name] = sym
            return Impedance(1/(sp.I * w_sym * sym))

        def s(z1: Impedance, z2: Impedance) -> Impedance:
            """
            Series combination of impedances.
            
            Parameters:
                z1 (Impedance): First impedance
                z2 (Impedance): Second impedance
            
            Returns:
                Impedance: Z_series = Z1 + Z2
            """
            return z1 + z2

        def p(z1: Impedance, z2: Impedance) -> Impedance:
            """
            Parallel combination of impedances.
            
            Parameters:
                z1 (Impedance): First impedance
                z2 (Impedance): Second impedance
            
            Returns:
                Impedance: Z_parallel = (Z1·Z2)/(Z1+Z2)
            """
            return z1 * z2 / (z1 + z2)

        # Evaluation environment with component and operation functions
        env = {'R': R_func, 'L': L_func, 'C': C_func, 's': s, 'p': p, 'w': w_sym, 'I': sp.I}

        # Add parentheses to component symbols: R → R()
        pattern = r'\b([RLC])\b(?!\()'
        circuit_proc = re.sub(pattern, r'\1()', self.circuit)

        # Evaluate circuit expression and separate real/imaginary parts
        imp = eval(circuit_proc, {}, env)
        expr = sp.together(imp.as_expr())
        A = sp.simplify(sp.re(expr))  # Real part: Re(Z)
        B = sp.simplify(sp.im(expr))  # Imaginary part: Im(Z)
        
        return A + sp.I * B

    def _coef_vectors(self, Z: sp.Expr) -> Tuple[List[sp.Expr], List[sp.Expr]]:
        """
        Extract coefficient vectors from rational impedance expression.
        
        Converts Z(ω) = N(ω)/D(ω) into polynomial coefficient vectors where:
        N(ω) = a₀ + a₁ω + a₂ω² + ... + aₙωⁿ
        D(ω) = b₀ + b₁ω + b₂ω² + ... + bₘωᵐ
        
        Parameters:
            Z (sp.Expr): Symbolic impedance expression Z(ω)
        
        Returns:
            Tuple[List[sp.Expr], List[sp.Expr]]: 
                - a: Numerator coefficients [a₀, a₁, ..., aₙ]
                - b: Denominator coefficients [b₀, b₁, ..., bₘ]
        
        Raises:
            ValueError: If frequency variable 'w' not found in expression
        """
        varname = "w"
        w = [s for s in Z.free_symbols if s.name == varname]
        if not w:
            raise ValueError(f"Frequency variable '{varname}' not found in expression")
        w = w[0]
        
        # Separate numerator and denominator
        num, den = sp.fraction(sp.together(sp.expand(Z)))
        num_poly, den_poly = sp.Poly(num, w), sp.Poly(den, w)
        
        # Extract coefficients in ascending order of powers
        a = [num_poly.coeff_monomial(w**k) for k in range(num_poly.degree()+1)]
        b = [den_poly.coeff_monomial(w**k) for k in range(den_poly.degree()+1)]
        
        return a, b

    def _vectors_convolution(self, a: List[sp.Expr], b: List[sp.Expr]) -> List[sp.Expr]:
        """
        Discrete convolution of symbolic coefficient vectors.
        
        Computes (a * b)[k] = Σᵢ a[i]·b[k-i] for polynomial multiplication.
        Used in derivative calculations via product rule.
        
        Parameters:
            a (List[sp.Expr]): First coefficient vector [a₀, a₁, ..., aₙ]
            b (List[sp.Expr]): Second coefficient vector [b₀, b₁, ..., bₘ]
        
        Returns:
            List[sp.Expr]: Convolution result of length n+m-1
                res[k] = Σᵢ₊ⱼ₌ₖ a[i]·b[j]
        """
        n, m = len(a), len(b)
        res = [sp.sympify(0) for _ in range(n + m - 1)]
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
        return res

    def _prime_coef_vertors(self, A: List[sp.Expr], B: List[sp.Expr]) -> Tuple[List[sp.Expr], List[sp.Expr]]:
        """
        Compute derivative coefficient vectors using quotient rule.
        
        For Z(ω) = N(ω)/D(ω), computes coefficients of:
        Z'(ω) = [N'(ω)D(ω) - N(ω)D'(ω)] / [D(ω)]²
        
        Uses the fact that d/dω[ωᵏ] = k·ωᵏ⁻¹ to compute polynomial derivatives.
        
        Parameters:
            A (List[sp.Expr]): Numerator coefficients N(ω)
            B (List[sp.Expr]): Denominator coefficients D(ω)
        
        Returns:
            Tuple[List[sp.Expr], List[sp.Expr]]:
                - Cprime: Numerator of Z'(ω) = N'D - ND'
                - Dprime: Denominator of Z'(ω) = D²
        """
        # Derivative coefficients: d/dω[Σ aₖωᵏ] = Σ k·aₖωᵏ⁻¹
        A_prime = [(i+1)*A[i+1] for i in range(len(A)-1)] + [0]
        B_prime = [(i+1)*B[i+1] for i in range(len(B)-1)] + [0]
        
        # Quotient rule: (N/D)' = (N'D - ND')/D²
        Cprime = [sp.simplify(t) for t in self._vectors_convolution(A_prime, B)]  # N'·D
        tmp = [sp.simplify(t) for t in self._vectors_convolution(A, B_prime)]     # N·D'
        Cprime = [sp.simplify(u - v) for u, v in zip(Cprime, tmp)]                # N'D - ND'
        Dprime = [sp.simplify(t) for t in self._vectors_convolution(B, B)]        # D²
        
        return Cprime, Dprime

    def _rational_func(self, A: List[sp.Expr], B: List[sp.Expr]) -> Callable:
        """
        Create optimized numerical evaluation function for rational expression.
        
        Converts symbolic rational function Z(ω) = N(ω)/D(ω) into a fast
        vectorized NumPy function using lambdify and matrix operations.
        
        Parameters:
            A (List[sp.Expr]): Numerator polynomial coefficients
            B (List[sp.Expr]): Denominator polynomial coefficients
        
        Returns:
            Callable: Function with signature f(params, w_values) → Z_values
                - params (List[float]): Component values [R1, R2, ..., L1, L2, ..., C1, C2, ...]
                - w_values (np.ndarray): Angular frequency array [rad/s]
                - Returns (np.ndarray): Complex impedance array Z(ω) [Ω]
            
            The function has attributes:
                - .symbols (List[str]): Ordered parameter names
                - .max_indices (dict): Maximum index for each component type
        """
        n = max(len(A), len(B))
        A = A + [0] * (n - len(A))
        B = B + [0] * (n - len(B))

        # Extract and sort RLC symbols
        symbols = set()
        for coef in A + B:
            if hasattr(coef, 'free_symbols'):
                symbols.update(coef.free_symbols)

        rlc_symbols = [sym for sym in symbols if str(sym)[0] in 'RLC']
        rlc_symbols.sort(key=lambda x: (str(x)[0], int(str(x)[1:])))

        max_indices = {'R': 0, 'L': 0, 'C': 0}
        for sym in rlc_symbols:
            sym_str = str(sym)
            prefix = sym_str[0]
            index = int(sym_str[1:])
            max_indices[prefix] = max(max_indices[prefix], index)

        # Create lambdified functions for each coefficient
        A_funcs = [sp.lambdify(rlc_symbols, coef, 'numpy') if coef != 0 else lambda *args: 0.0 for coef in A]
        B_funcs = [sp.lambdify(rlc_symbols, coef, 'numpy') if coef != 0 else lambda *args: 0.0 for coef in B]

        def optimized_function(symbol_list: List[float], w_values: np.ndarray) -> np.ndarray:
            """
            Vectorized evaluation of rational impedance function.
            
            Parameters:
                symbol_list (List[float]): Component values in order of .symbols attribute
                w_values (np.ndarray): Angular frequencies [rad/s], shape (m,)
            
            Returns:
                np.ndarray: Complex impedances [Ω], shape (m,)
            """
            w_vals = np.asarray(w_values, dtype=np.complex128)

            # Evaluate coefficients at given parameter values
            A_vals = np.array([func(*symbol_list) for func in A_funcs], dtype=np.complex128)
            B_vals = np.array([func(*symbol_list) for func in B_funcs], dtype=np.complex128)

            # Vectorized polynomial evaluation: Z(ω) = Σ aₖωᵏ / Σ bₖωᵏ
            powers = np.arange(n)
            W_matrix = w_vals[:, np.newaxis] ** powers[np.newaxis, :]

            numerator = np.dot(W_matrix, A_vals)
            denominator = np.dot(W_matrix, B_vals)

            return np.divide(numerator, denominator, out=np.full_like(numerator, np.inf), where=denominator!=0)

        optimized_function.symbols = [str(sym) for sym in rlc_symbols]
        optimized_function.max_indices = max_indices
        return optimized_function

    def _build_bounds(self,
                      C_bounds: Tuple[float, float],
                      L_bounds: Tuple[float, float],
                      R_bounds: Tuple[float, float]) -> List[Tuple[float, float]]:
        """
        Build parameter bounds list from component-type bounds.

        Parameters:
            C_bounds: (min, max) for capacitors [F]
            L_bounds: (min, max) for inductors [H]
            R_bounds: (min, max) for resistors [Ohm]

        Returns:
            List of (lower, upper) tuples, one per symbolic parameter.
        """
        default_bounds = {'R': R_bounds, 'L': L_bounds, 'C': C_bounds}
        return [default_bounds.get(sym[0], (1e-10, 1e3))
                for sym in self.rational_expression.symbols]

    def _fit_common(self,
                    W: np.ndarray,
                    Z: np.ndarray,
                    bounds: List[Tuple[float, float]],
                    de_scalar_fn: Callable,
                    ls_residual_fn: Callable,
                    de_kwargs: dict) -> Tuple[np.ndarray, float]:
        """
        Two-phase fitting engine shared by fit_norm and fit_nyquist.

        Phase 1 -- differential_evolution (global):
            Explores the full parameter space stochastically.
        Phase 2 -- least_squares with Trust Region Reflective (local):
            Refines the DE solution to high precision using gradient info.

        Parameters:
            W: Angular frequency array [rad/s], shape (n,)
            Z: Complex impedance measurements, shape (n,)
            bounds: Per-parameter (lower, upper) bounds.
            de_scalar_fn: Scalar objective for differential_evolution.
                          Signature: f(params) -> float
            ls_residual_fn: Vector residual for least_squares.
                            Signature: f(params) -> ndarray of shape (m,)
            de_kwargs: Extra keyword arguments forwarded to
                       scipy.optimize.differential_evolution.

        Returns:
            Tuple of (optimal_params, error) where error is
            max|Z_exp - Z_model| (supremum norm).
        """
        from scipy.optimize import differential_evolution, least_squares

        # Phase 1: global search with differential evolution
        merged_de = dict(
            seed=42,
            tol=1e-8,
            maxiter=1000,
            polish=False,
            init='sobol',
            mutation=(0.5, 1.5),
            recombination=0.9,
            popsize=20,
        )
        merged_de.update(de_kwargs or {})

        result_de = differential_evolution(
            func=de_scalar_fn,
            bounds=bounds,
            **merged_de,
        )

        # Phase 2: local refinement with Trust Region Reflective
        lower = [b[0] for b in bounds]
        upper = [b[1] for b in bounds]

        result_ls = least_squares(
            fun=ls_residual_fn,
            x0=result_de.x,
            bounds=(lower, upper),
            method='trf',
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=50000,
        )

        # Final error: supremum norm |Z_exp - Z_model|
        f = self.rational_expression
        W_arr = np.asarray(W, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.complex128)
        Z_model = f(result_ls.x, W_arr)
        error = float(np.max(np.abs(Z_arr - Z_model)))

        return result_ls.x, error

    # ------------------------------------------------------------------
    # Public fitting methods
    # ------------------------------------------------------------------

    def fit_norm(self,
                 W: np.ndarray,
                 Z: np.ndarray,
                 C_bounds: Tuple[float, float] = (1e-12, 1e-3),
                 L_bounds: Tuple[float, float] = (1e-6, 1e-3),
                 R_bounds: Tuple[float, float] = (1.0, 1000.0),
                 de_kwargs: dict = None) -> Tuple[np.ndarray, float]:
        """
        Fit circuit parameters by minimising the absolute magnitude error.

        Objective (per frequency point):
            r_i = |Z_model(w_i)| - |Z_exp(w_i)|

        Uses differential_evolution (global) followed by least_squares/trf
        (local) for high-precision refinement.

        Parameters:
            W: Angular frequency array [rad/s], shape (n,)
            Z: Complex impedance measurements, shape (n,)
            C_bounds: Capacitance bounds [F] (default 1 pF -- 1 mF)
            L_bounds: Inductance bounds [H] (default 1 uH -- 1 mH)
            R_bounds: Resistance bounds [Ohm] (default 1 -- 1000)
            de_kwargs: Extra kwargs forwarded to differential_evolution.

        Returns:
            (params, error):
                params -- optimal component values, same order as .symbols
                error  -- max|Z_exp - Z_model| (supremum complex norm)
        """
        f = self.rational_expression
        num_params = len(f.symbols)
        if num_params == 0:
            return np.array([]), 0.0

        W_arr = np.asarray(W, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.complex128)
        Z_mag = np.abs(Z_arr)
        bounds = self._build_bounds(C_bounds, L_bounds, R_bounds)

        def de_scalar(params):
            try:
                Z_m = f(params, W_arr)
                return float(np.sum((np.abs(Z_m) - Z_mag) ** 2))
            except Exception:
                return 1e20

        def ls_residual(params):
            try:
                Z_m = f(params, W_arr)
                return np.abs(Z_m) - Z_mag
            except Exception:
                return np.full_like(Z_mag, 1e10)

        return self._fit_common(W_arr, Z_arr, bounds, de_scalar, ls_residual, de_kwargs)

    def fit_nyquist(self,
                    W: np.ndarray,
                    Z: np.ndarray,
                    C_bounds: Tuple[float, float] = (1e-12, 1e-3),
                    L_bounds: Tuple[float, float] = (1e-6, 1e-3),
                    R_bounds: Tuple[float, float] = (1.0, 1000.0),
                    de_kwargs: dict = None) -> Tuple[np.ndarray, float]:
        """
        Fit circuit parameters in the complex (Nyquist) plane.

        Residual vector (length 2n):
            r = [Re(Z_model) - Re(Z_exp),  Im(Z_model) - Im(Z_exp)]

        This gives the least_squares optimizer separate leverage on both
        the real and imaginary parts and is the standard CNLS approach
        used in impedance spectroscopy.

        Parameters:
            W: Angular frequency array [rad/s], shape (n,)
            Z: Complex impedance measurements, shape (n,)
            C_bounds: Capacitance bounds [F] (default 1 pF -- 1 mF)
            L_bounds: Inductance bounds [H] (default 1 uH -- 1 mH)
            R_bounds: Resistance bounds [Ohm] (default 1 -- 1000)
            de_kwargs: Extra kwargs forwarded to differential_evolution.

        Returns:
            (params, error):
                params -- optimal component values, same order as .symbols
                error  -- max|Z_exp - Z_model| (supremum complex norm)
        """
        f = self.rational_expression
        num_params = len(f.symbols)
        if num_params == 0:
            return np.array([]), 0.0

        W_arr = np.asarray(W, dtype=np.float64)
        Z_arr = np.asarray(Z, dtype=np.complex128)
        bounds = self._build_bounds(C_bounds, L_bounds, R_bounds)

        re_exp = Z_arr.real
        im_exp = Z_arr.imag

        def de_scalar(params):
            try:
                Z_m = f(params, W_arr)
                return float(np.sum((Z_m.real - re_exp) ** 2 + (Z_m.imag - im_exp) ** 2))
            except Exception:
                return 1e20

        def ls_residual(params):
            try:
                Z_m = f(params, W_arr)
                return np.concatenate([Z_m.real - re_exp, Z_m.imag - im_exp])
            except Exception:
                return np.full(2 * len(W_arr), 1e10)

        return self._fit_common(W_arr, Z_arr, bounds, de_scalar, ls_residual, de_kwargs)
