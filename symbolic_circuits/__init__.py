"""
Symbolic Circuit Analysis Library
==================================

A Python library for symbolic analysis and parameter extraction of electrical circuits
using symbolic mathematics and optimization algorithms.

Main Components:
    - Circuit generation and topology manipulation
    - Symbolic impedance expression parsing
    - Rational function approximation
    - Parameter fitting using global optimization
    - Data preprocessing utilities

Author: Scientific Computing Team
License: MIT
"""

from .core import symbolic_circuit
from .generation import N_generations, G_next, permutaciones
from .fitting import find_nearest_circuit, find_nearest_circuit_brute
from .generation import mutation_matrix
from .preprocessing import select_train_data

__version__ = "2.0.0"
__all__ = [
    'symbolic_circuit',
    'N_generations',
    'G_next',
    'permutaciones',
    'mutation_matrix',
    'find_nearest_circuit',
    'find_nearest_circuit_brute',
    'select_train_data',
]
