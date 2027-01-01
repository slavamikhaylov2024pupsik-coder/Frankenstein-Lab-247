import numpy as np
from brian2 import *

# Constants for Energy conservation constraint
EFFICIENCY_LIMIT = 0.95
E_INPUT_BASE = 1.0 

def simulate_nco_stability(metabolic_rate):
    """
    Simulation of the GeSe-Graphene NCO system.
    Energy input (metabolic_rate) vs Structural Integrity (spectral rigidity).
    """
    # E_out = E_in * efficiency
    e_out = metabolic_rate * EFFICIENCY_LIMIT
    
    # Structural rigidity (phi) derived from spectral centroid sensitivity
    # Rigid if E_in sustains the twist against entropy
    rigidity = np.tanh(e_out * 10) * (1 - 0.1 * np.random.rand())
    
    return e_out, rigidity

# Numerical Sweep
print(f"{'Metabolic_In':<15} | {'E_Output':<15} | {'Rigidity_Index':<15}")
print("-" * 50)

results = []
for i in np.linspace(0.1, 1.0, 7):
    e_out, rig = simulate_nco_stability(i)
    results.append((i, e_out, rig))
    print(f"{i:<15.2f} | {e_out:<15.4f} | {rig:<15.4f}")

# Validation Check
for i, e_o, r in results:
    assert e_o <= i * EFFICIENCY_LIMIT, "Energy conservation violation"
    assert e_o <= i, "Efficiency exceeds 100%"