# Symbolic Circuits

Automatic identification of equivalent-circuit models from impedance spectroscopy data.

Given a complex impedance spectrum **Z(w)**, the library generates all topologically distinct RLC circuits up to *N* components, fits each one, and ranks them by error -- returning both the best topology and its component values.

## Installation

```bash
pip install git+https://github.com/cmurillos/Circuit-Symbolic-Regressor.git
```

## How it works

1. **Circuit generation** -- enumerates every unique series/parallel RLC topology with up to *N* elements (`N_generations`).
2. **Symbolic impedance** -- parses each topology string into a rational function Z(w) = P(w)/Q(w) via SymPy and compiles a fast NumPy evaluator.
3. **Parameter fitting** -- two methods, chooseable per use-case:
   - `fit_nyquist` -- CNLS on Re/Im residuals (standard EIS approach).
   - `fit_norm` -- minimises absolute |Z| error (Bode-oriented).
   
   Both use `differential_evolution` (global) followed by `least_squares` with Trust Region Reflective (local).
4. **Tree search** -- `find_nearest_circuit` builds a containment tree from the mutation matrix and performs BFS with branch-and-bound pruning, searching from simple to complex and skipping subtrees that cannot beat the current best.

## Quick start

```python
import numpy as np
from symbolic_circuits import symbolic_circuit, find_nearest_circuit

# --- Synthetic data from a known circuit ---
cir = symbolic_circuit("s(R,p(C,R))")
omega = 2 * np.pi * np.logspace(0, 5, 100)
Z_data = cir.rational_expression([1e-5, 50.0, 200.0], omega)

# --- Recover the topology automatically ---
results = find_nearest_circuit(
    omega, Z_data, N=2,
    fit_mode='nyquist',
    verbose=True,
)
best_circuit, best_params, best_error = results[0]
print(best_circuit, best_params, best_error)
```

## Circuit notation

| String | Meaning |
|---|---|
| `R` | Resistor |
| `L` | Inductor |
| `C` | Capacitor |
| `s(A,B)` | A in series with B |
| `p(A,B)` | A in parallel with B |

Nest freely: `s(R,p(L,s(R,C)))`.

## API reference

### `symbolic_circuit(circuit_str)`

Core class. Parses the topology and exposes:

| Attribute / Method | Description |
|---|---|
| `.circuit` | Original topology string |
| `.rational_expression(params, w)` | Evaluate Z(w) numerically |
| `.rational_expression.symbols` | Ordered list of parameter names |
| `.complex_expression` | SymPy symbolic Z(w) |
| `.fit_nyquist(W, Z, ...)` | Fit Re/Im residuals (CNLS) |
| `.fit_norm(W, Z, ...)` | Fit \|Z\| residuals |

Both `fit_*` methods accept `C_bounds`, `L_bounds`, `R_bounds`, and `de_kwargs` (forwarded to `differential_evolution`). They return `(params, error)`.

### `find_nearest_circuit(t, Z, N=3, ...)`

Branch-and-bound tree search over all topologies up to *N* generations. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `fit_mode` | `'nyquist'` | `'nyquist'` or `'norm'` |
| `pruning_factor` | `2.0` | Subtree pruned when parent error > factor * best |
| `verbose` | `False` | Print progress |

Returns a list of `[circuit_str, params, error]` sorted by ascending error.

### `find_nearest_circuit_brute(...)`

Same interface, no pruning. Useful as a reference baseline.

### `N_generations(N)`

Returns all distinct circuit strings with up to *N* components.

### `mutation_matrix(N)`

Returns the binary containment matrix M where M[i,j] = 1 iff circuit *i* is a sub-circuit of circuit *j*.

### `select_train_data(W, Z, tolerance, smooth_window)`

Smooths and simplifies noisy impedance data before fitting.

## Examples

See [`examples/`](examples/):

- **`basic_usage.py`** -- evaluate a circuit symbolically and numerically.
- **`retrieve_parameters.py`** -- fit parameters of a known topology.
- **`tree_search_example.py`** -- full pipeline: synthetic data, tree search, fit comparison, and plots.

## Requirements

`numpy`, `scipy`, `sympy`, `pandas`, `shapely`.

```bash
pip install -r requirements.txt
```

## License

MIT
