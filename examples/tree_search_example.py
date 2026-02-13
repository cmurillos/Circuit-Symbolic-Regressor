"""
Tree-search example for symbolic_circuits v2.

Demonstrates
------------
1. Generating synthetic impedance data from a known circuit with noise.
2. Running ``find_nearest_circuit`` (branch-and-bound tree search) to
   recover the topology automatically.
3. Comparing ``fit_norm`` vs ``fit_nyquist`` on the best-found topology.
4. Plotting: Nyquist comparison, Bode magnitude, and search-progress bar.
"""

import numpy as np
import matplotlib.pyplot as plt
from symbolic_circuits import symbolic_circuit, find_nearest_circuit


def main():
    # ------------------------------------------------------------------
    # 1. Ground-truth circuit and synthetic data
    # ------------------------------------------------------------------
    true_circuit_str = "s(R,p(C,R))"
    true_cir = symbolic_circuit(true_circuit_str)

    # True component values  (order follows .symbols)
    # For s(R,p(C,R)):  symbols = ['C1', 'R1', 'R2']
    print(f"Ground-truth circuit : {true_circuit_str}")
    print(f"Symbol order         : {true_cir.rational_expression.symbols}")

    C1_true = 1e-5   # 10 uF
    R1_true = 50.0   # 50 Ohm
    R2_true = 200.0  # 200 Ohm
    true_params = [C1_true, R1_true, R2_true]

    # Frequency sweep: 1 Hz -- 100 kHz  (angular frequencies)
    freqs_hz = np.logspace(0, 5, 120)
    omega = 2.0 * np.pi * freqs_hz

    Z_true = true_cir.rational_expression(true_params, omega)

    # Add 1 % complex Gaussian noise
    rng = np.random.default_rng(0)
    noise_level = 0.01
    noise = noise_level * np.abs(Z_true) * (rng.standard_normal(len(Z_true))
                                             + 1j * rng.standard_normal(len(Z_true)))
    Z_noisy = Z_true + noise

    # ------------------------------------------------------------------
    # 2. Tree search to recover the topology
    # ------------------------------------------------------------------
    print("\n--- Running branch-and-bound tree search (N=2) ---\n")

    results = find_nearest_circuit(
        t=omega,
        Z=Z_noisy,
        N=2,
        fit_mode='nyquist',
        pruning_factor=2.0,
        C_bounds=(1e-8, 1e-2),
        L_bounds=(1e-6, 1e-1),
        R_bounds=(1.0, 500.0),
        de_kwargs={'maxiter': 300, 'popsize': 15, 'tol': 1e-7},
        verbose=True,
    )

    print("\n--- Top 5 results (sorted by error) ---")
    for rank, (cir_str, params, err) in enumerate(results[:5], 1):
        print(f"  {rank}. {cir_str:<35s}  error = {err:.6e}")

    best_cir_str, best_params, best_err = results[0]
    print(f"\nBest topology: {best_cir_str}  (error = {best_err:.4e})")

    # ------------------------------------------------------------------
    # 3. Compare fit_norm vs fit_nyquist on the best topology
    # ------------------------------------------------------------------
    best_cir = symbolic_circuit(best_cir_str)

    params_norm, err_norm = best_cir.fit_norm(
        omega, Z_noisy,
        C_bounds=(1e-8, 1e-2),
        L_bounds=(1e-6, 1e-1),
        R_bounds=(1.0, 500.0),
        de_kwargs={'maxiter': 500, 'popsize': 20},
    )
    params_nyq, err_nyq = best_cir.fit_nyquist(
        omega, Z_noisy,
        C_bounds=(1e-8, 1e-2),
        L_bounds=(1e-6, 1e-1),
        R_bounds=(1.0, 500.0),
        de_kwargs={'maxiter': 500, 'popsize': 20},
    )

    Z_norm = best_cir.rational_expression(params_norm, omega)
    Z_nyq  = best_cir.rational_expression(params_nyq, omega)

    print(f"\nfit_norm    params = {params_norm}  error = {err_norm:.4e}")
    print(f"fit_nyquist params = {params_nyq}   error = {err_nyq:.4e}")

    # ------------------------------------------------------------------
    # 4. Plots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 4a. Nyquist
    ax = axes[0]
    ax.plot(Z_noisy.real, -Z_noisy.imag, 'o', ms=3, alpha=0.4, label='Noisy data')
    ax.plot(Z_true.real,  -Z_true.imag,  'k-', lw=2, label='Ground truth')
    ax.plot(Z_norm.real,  -Z_norm.imag,  '--', lw=1.5, label=f'fit_norm  (err={err_norm:.2e})')
    ax.plot(Z_nyq.real,   -Z_nyq.imag,  '-.', lw=1.5, label=f'fit_nyquist (err={err_nyq:.2e})')
    ax.set_xlabel('Re(Z) [Ohm]')
    ax.set_ylabel('-Im(Z) [Ohm]')
    ax.set_title('Nyquist diagram')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # 4b. Bode magnitude
    ax = axes[1]
    ax.loglog(freqs_hz, np.abs(Z_noisy), 'o', ms=3, alpha=0.4, label='Noisy data')
    ax.loglog(freqs_hz, np.abs(Z_true),  'k-', lw=2, label='Ground truth')
    ax.loglog(freqs_hz, np.abs(Z_norm),  '--', lw=1.5, label='fit_norm')
    ax.loglog(freqs_hz, np.abs(Z_nyq),   '-.', lw=1.5, label='fit_nyquist')
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('|Z| [Ohm]')
    ax.set_title('Bode magnitude')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)

    # 4c. Search progress: error vs circuit complexity
    ax = axes[2]
    complexities = [len(r[0]) for r in results]
    errors       = [r[2] for r in results]
    ax.semilogy(complexities, errors, 'o', ms=5, alpha=0.7)
    ax.set_xlabel('Circuit string length (complexity proxy)')
    ax.set_ylabel('Fit error (sup norm)')
    ax.set_title('Tree-search landscape')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('tree_search_results.png', dpi=200, bbox_inches='tight')
    print("\nPlot saved as 'tree_search_results.png'")
    plt.show()


if __name__ == "__main__":
    main()
