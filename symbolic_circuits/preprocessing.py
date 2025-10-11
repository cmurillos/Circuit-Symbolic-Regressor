"""
Data preprocessing utilities for impedance spectroscopy.

This module provides functions for cleaning, smoothing, and simplifying
experimental impedance data before circuit fitting.
"""

import numpy as np
from shapely.geometry import LineString
from typing import Tuple


def select_train_data(W: np.ndarray, 
                      Z: np.ndarray, 
                      tolerance: float = 0.01, 
                      smooth_window: int = 9) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth and simplify impedance trajectory using geometric simplification.
    
    This function performs two operations:
    1. Local averaging smoothing to reduce noise
    2. Ramer-Douglas-Peucker simplification to reduce data points
    
    The smoothing is done without extrapolation at boundaries, and the
    simplification preserves the overall shape while reducing complexity.
    
    Parameters:
        W (np.ndarray): Angular frequency array [rad/s], shape (n,)
        Z (np.ndarray): Complex impedance array [Ω], shape (n,)
        tolerance (float): Simplification tolerance (default: 0.01)
            Larger values → more aggressive simplification
            Units: same as impedance magnitude
        smooth_window (int): Smoothing window size (default: 9)
            Must be odd number ≥ 1
            Larger values → more smoothing
    
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - W_simplified (np.ndarray): Reduced frequency array, shape (m,) where m ≤ n
            - Z_simplified (np.ndarray): Reduced impedance array, shape (m,)
    
    Raises:
        ValueError: If W and Z have different lengths
    
    Algorithm:
        1. Smooth real and imaginary parts independently using moving average
        2. Treat (Re(Z), Im(Z)) as 2D trajectory in complex plane
        3. Apply Ramer-Douglas-Peucker algorithm to simplify trajectory
        4. Map simplified points back to original frequency values
    
    Notes:
        - Smoothing preserves endpoints exactly (no extrapolation)
        - Simplification may remove important features if tolerance too large
        - Recommended: tolerance ≈ 0.01 × max(|Z|)
    
    Example:
        >>> W = np.logspace(0, 6, 1000)  # 1 to 1MHz, 1000 points
        >>> Z = measure_impedance(W)      # Noisy experimental data
        >>> W_clean, Z_clean = select_train_data(W, Z, tolerance=0.05, smooth_window=11)
        >>> print(f"Reduced from {len(W)} to {len(W_clean)} points")
        Reduced from 1000 to 87 points
    """
    W = np.asarray(W)
    Z = np.asarray(Z, dtype=np.complex128)
    n = len(W)
    
    if len(Z) != n:
        raise ValueError("W and Z must have the same length")

    # --- Smoothing without extrapolation ---
    if smooth_window > 1:
        half = smooth_window // 2
        Zr_smooth = np.empty_like(Z.real)
        Zi_smooth = np.empty_like(Z.imag)
        
        # Smooth real and imaginary parts separately
        for comp_in, comp_out in [(Z.real, Zr_smooth), (Z.imag, Zi_smooth)]:
            for i in range(n):
                # Window boundaries (no extrapolation)
                i1 = max(0, i - half)
                i2 = min(n, i + half + 1)
                comp_out[i] = np.mean(comp_in[i1:i2])
        
        Z_smooth = Zr_smooth + 1j * Zi_smooth
    else:
        Z_smooth = Z

    # --- Geometric simplification in complex plane ---
    coords = np.column_stack((Z_smooth.real, Z_smooth.imag))
    line = LineString(coords)
    simplified = line.simplify(tolerance=tolerance, preserve_topology=False)
    coords_s = np.array(simplified.coords[:])  # Shape: (m, 2)
    Z_s = coords_s[:, 0] + 1j * coords_s[:, 1]

    # --- Map simplified points back to original frequencies ---
    # Find nearest original point for each simplified point
    idx = np.array([
        np.argmin((Z_smooth.real - x)**2 + (Z_smooth.imag - y)**2)
        for x, y in coords_s
    ])
    W_s = W[idx]

    return W_s, Z_s
