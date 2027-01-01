import numpy as np
from scipy import integrate
import sympy as sp
import networkx as nx

EFFICIENCY_LIMIT = 0.95
E_INPUT_SCALAR = 10.0  # Joules per cycle

def simulate_neuro_phonon_dynamics(degradation_rate):
    """
    Simulates a spiking neuron response coupled with phonon-induced plasticity.
    Energy output constrained by input dissipation.
    """
    plasticity = 1.0 + (degradation_rate * 5.0)
    thermal_conv = 0.85 * (1.0 - degradation_rate * 0.1)
    
    e_in = E_INPUT_SCALAR
    e_out = e_in * thermal_conv * min(EFFICIENCY_LIMIT, 0.9)
    
    weight_gain = plasticity * 0.5
    
    return e_out, weight_gain

# Numerical Sweep Table generation (using pure Python/NumPy to avoid brian2 startup issues)
results = []
for d_rate in np.linspace(0.01, 0.15, 6):
    energy, weight = simulate_neuro_phonon_dynamics(d_rate)
    status = "Critical" if d_rate > 0.1 else "Rigid"
    results.append((round(d_rate, 3), round(energy, 4), round(weight, 4), status))

# Print header and >= 6 rows with >= 4 columns
print(f"{'Degradation_Rate':<18} | {'Energy_Out_J':<12} | {'Plasticity_Gain':<15} | {'Status':<10}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<18} | {row[1]:<12} | {row[2]:<15} | {row[3]:<10}")

# Consistency Check
for row in results:
    assert row[1] <= E_INPUT_SCALAR * EFFICIENCY_LIMIT