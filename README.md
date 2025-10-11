# Symbolic Circuits

A Python library for symbolic analysis and parameter extraction of electrical circuits using symbolic mathematics and global optimization.

## Features

- **Symbolic Circuit Analysis**: Parse circuit topology strings and generate symbolic impedance expressions
- **Automatic Circuit Generation**: Generate all topologically distinct circuits with N components
- **Parameter Fitting**: Extract component values from experimental impedance data using global optimization
- **Data Preprocessing**: Smooth and simplify noisy impedance measurements
- **Model Selection**: Automatically find the best-fitting circuit topology

## Installation

### From PyPI (when published)

\`\`\`bash
pip install symbolic_circuits
\`\`\`

### From source

\`\`\`bash
git clone https://github.com/yourusername/symbolic_circuits.git
cd symbolic_circuits
pip install -e .
\`\`\`

### For Google Colab

\`\`\`python
# Install directly from GitHub
!pip install git+https://github.com/yourusername/symbolic_circuits.git

# Or upload the package and install locally
!pip install symbolic_circuits-1.0.0-py3-none-any.whl
\`\`\`

## Quick Start

### Basic Circuit Analysis

\`\`\`python
import numpy as np
from symbolic_circuits import symbolic_circuit

# Define a circuit: R in series with parallel LC
circuit = symbolic_circuit("s(R,p(L,C))")

# Generate impedance values
frequencies = np.logspace(0, 6, 100)  # 1 Hz to 1 MHz
omega = 2 * np.pi * frequencies

# Evaluate with specific component values: R=100Ω, L=1mH, C=1µF
params = [100, 1e-3, 1e-6]
Z = circuit.rational_expression(params, omega)

print(f"Impedance at 1kHz: {Z[50]:.2f} Ω")
\`\`\`

### Parameter Fitting

\`\`\`python
from symbolic_circuits import symbolic_circuit
import numpy as np

# Experimental data
frequencies = np.logspace(0, 6, 100)
omega = 2 * np.pi * frequencies
Z_measured = measure_impedance(frequencies)  # Your measurement function

# Fit circuit model to data
circuit = symbolic_circuit("s(R,p(L,C))")
params, error = circuit.fit(omega, Z_measured, global_tries=5)

print(f"Fitted parameters: R={params[0]:.2f}Ω, L={params[1]:.2e}H, C={params[2]:.2e}F")
print(f"Fitting error: {error:.2e}")
\`\`\`

### Automatic Model Selection

\`\`\`python
from symbolic_circuits import find_nearest_circuit, select_train_data
import numpy as np

# Preprocess noisy data
omega_clean, Z_clean = select_train_data(omega, Z_measured, 
                                         tolerance=0.05, 
                                         smooth_window=11)

# Find best circuit topology (up to 3 components)
results = find_nearest_circuit(omega_clean, Z_clean, N=3)

# Display top 3 models
for i, (circuit, params, error) in enumerate(results[:3]):
    print(f"{i+1}. Circuit: {circuit}")
    print(f"   Error: {error:.2e}")
    print(f"   Parameters: {params}\n")
\`\`\`

### Generate All Circuit Topologies

\`\`\`python
from symbolic_circuits import N_generations

# Generate all circuits with up to 3 components
circuits = N_generations(3)

print(f"Total circuits: {len(circuits)}")
print("Examples:")
for circuit in circuits[:5]:
    print(f"  - {circuit}")
\`\`\`

## Circuit Notation

Circuits are represented as strings using the following notation:

- **Components**: `R` (resistor), `L` (inductor), `C` (capacitor)
- **Series**: `s(Z1, Z2)` - series combination
- **Parallel**: `p(Z1, Z2)` - parallel combination

### Examples

| Circuit String | Description | Equivalent Circuit |
|---------------|-------------|-------------------|
| `R` | Single resistor | —[R]— |
| `s(R,L)` | R in series with L | —[R]—[L]— |
| `p(R,C)` | R in parallel with C | —[R∥C]— |
| `s(R,p(L,C))` | R in series with parallel LC | —[R]—[L∥C]— |
| `p(s(R,L),C)` | Series RL in parallel with C | —[(R—L)∥C]— |

## API Reference

### Core Classes

#### `symbolic_circuit(circuit: str)`

Main class for circuit analysis.

**Parameters:**
- `circuit` (str): Circuit topology string

**Attributes:**
- `complex_expression`: Symbolic impedance Z(ω)
- `rational_expression`: Optimized numerical evaluation function
- `symbols`: List of component parameter names

**Methods:**
- `fit(W, Z, global_tries=1, C_bounds=(1e-12,1e-3), L_bounds=(1e-6,1e-3), R_bounds=(1.0,1000.0))`: Fit parameters to data

### Generation Functions

#### `N_generations(N: int) -> List[str]`

Generate all topologically distinct circuits with up to N components.

**Parameters:**
- `N` (int): Maximum number of components

**Returns:**
- List of circuit strings

### Fitting Functions

#### `find_nearest_circuit(t, Z, N=3, tol=0.01, C_bounds=..., L_bounds=..., R_bounds=...) -> List`

Find best-fitting circuit topology.

**Parameters:**
- `t` (np.ndarray): Angular frequencies [rad/s]
- `Z` (np.ndarray): Complex impedances [Ω]
- `N` (int): Maximum components to consider
- Bounds: Component value search ranges

**Returns:**
- Sorted list of [circuit, parameters, error]

### Preprocessing Functions

#### `select_train_data(W, Z, tolerance=0.01, smooth_window=9) -> Tuple`

Smooth and simplify impedance data.

**Parameters:**
- `W` (np.ndarray): Frequencies
- `Z` (np.ndarray): Impedances
- `tolerance` (float): Simplification tolerance
- `smooth_window` (int): Smoothing window size

**Returns:**
- Tuple of (W_simplified, Z_simplified)

## Mathematical Background

### Impedance Models

The library uses symbolic mathematics to represent circuit impedances:

- **Resistor**: $$Z_R = R$$
- **Inductor**: $$Z_L = j\omega L$$
- **Capacitor**: $$Z_C = \frac{1}{j\omega C}$$
- **Series**: $$Z_s = Z_1 + Z_2$$
- **Parallel**: $$Z_p = \frac{Z_1 Z_2}{Z_1 + Z_2}$$

### Optimization

Parameter fitting uses a two-phase approach:

1. **Global Search**: SHGO (Simplicial Homology Global Optimization) with multiple restarts
2. **Local Refinement**: Nelder-Mead simplex method

The objective function minimizes the supremum norm (L∞) after AAA rational approximation:

$$\min_{\theta} \max_{\omega} |Z_{\text{exp}}(\omega) - Z_{\text{model}}(\omega, \theta)|$$

## Examples

See the `examples/` directory for complete examples:

- `basic_usage.py`: Simple circuit analysis
- `parameter_fitting.py`: Fit circuit to synthetic data
- `model_selection.py`: Automatic topology selection
- `colab_tutorial.ipynb`: Interactive Colab notebook

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this library in your research, please cite:

```bibtex
@software{symbolic_circuits,
  title = {Symbolic Circuits: A Python Library for Circuit Analysis},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/symbolic_circuits}
}
