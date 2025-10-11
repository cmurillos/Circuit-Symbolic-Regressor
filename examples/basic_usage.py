"""
Basic usage example for symbolic_circuits library.

This script demonstrates:
1. Creating a symbolic circuit
2. Evaluating impedance at specific frequencies
3. Plotting Nyquist and Bode diagrams
"""

import numpy as np
import matplotlib.pyplot as plt
from symbolic_circuits import symbolic_circuit


def main():
    # Define circuit: R in series with parallel LC
    circuit_string = "s(R,p(L,C))"
    circuit = symbolic_circuit(circuit_string)
    
    print(f"Circuit: {circuit_string}")
    print(f"Parameters: {circuit.rational_expression.symbols}")
    
    # Component values
    R = 100      # Ω
    L = 1e-3     # H (1 mH)
    C = 1e-6     # F (1 µF)
    params = [R, L, C]
    
    # Frequency range: 1 Hz to 1 MHz
    frequencies = np.logspace(0, 6, 1000)
    omega = 2 * np.pi * frequencies
    
    # Calculate impedance
    Z = circuit.rational_expression(params, omega)
    
    # Create plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Nyquist plot
    axes[0].plot(Z.real, -Z.imag, 'b-', linewidth=2)
    axes[0].set_xlabel('Re(Z) [Ω]')
    axes[0].set_ylabel('-Im(Z) [Ω]')
    axes[0].set_title('Nyquist Plot')
    axes[0].grid(True, alpha=0.3)
    axes[0].axis('equal')
    
    # Bode magnitude
    axes[1].loglog(frequencies, np.abs(Z), 'b-', linewidth=2)
    axes[1].set_xlabel('Frequency [Hz]')
    axes[1].set_ylabel('|Z| [Ω]')
    axes[1].set_title('Bode Magnitude')
    axes[1].grid(True, alpha=0.3)
    
    # Bode phase
    phase = np.angle(Z, deg=True)
    axes[2].semilogx(frequencies, phase, 'b-', linewidth=2)
    axes[2].set_xlabel('Frequency [Hz]')
    axes[2].set_ylabel('Phase [°]')
    axes[2].set_title('Bode Phase')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('circuit_analysis.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as 'circuit_analysis.png'")
    plt.show()
    
    # Print some values
    print(f"\nImpedance at selected frequencies:")
    for f in [1, 100, 10000, 1000000]:
        idx = np.argmin(np.abs(frequencies - f))
        print(f"  {f:7.0f} Hz: Z = {Z[idx].real:8.2f} + j{Z[idx].imag:8.2f} Ω  (|Z| = {np.abs(Z[idx]):8.2f} Ω)")


if __name__ == "__main__":
    main()
