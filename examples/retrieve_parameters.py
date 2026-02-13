import numpy as np
import matplotlib.pyplot as plt
from symbolic_circuits import symbolic_circuit

# --- Circuit configuration ---
cir = symbolic_circuit('s(R,p(L,s(C,R)))')

# True component values
C1, L1, R1, R2 = 1e-4, 2e-3, 20, 50

# Angular frequency sweep
angular_frequencies = np.linspace(1, 1e7, 100)

# Ideal impedance
impedance_ideal = cir.rational_expression([C1, L1, R1, R2], angular_frequencies)

# Parameter fitting (using fit_nyquist for complex-plane CNLS)
params, error = cir.fit_nyquist(
    angular_frequencies, impedance_ideal,
    C_bounds=(1e-6, 1e0),
    L_bounds=(1e-6, 1e0),
    R_bounds=(1e-2, 1e2)
)

# Impedance computed from fitted parameters
impedance_fit = cir.rational_expression(params, angular_frequencies)

# --- Clean and aesthetic Nyquist plot ---
plt.figure(figsize=(8, 6))
plt.plot(np.real(impedance_ideal), np.imag(impedance_ideal),
         label='Original Impedance', linewidth=2)
plt.plot(np.real(impedance_fit), np.imag(impedance_fit),
         label='Fitted Impedance', linestyle='--', linewidth=2)

# Labels and display settings
plt.title('Nyquist Diagram of Fitted Circuit', fontsize=14)
plt.xlabel('Real(Z) [Ω]', fontsize=12)
plt.ylabel('Imag(Z) [Ω]', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()

print("\nRecovered parameters:")
print(params)
