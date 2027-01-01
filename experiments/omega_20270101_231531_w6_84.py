import numpy as np
import pandas as pd

def simulate_meta_device(isotope_decay_rate, base_stiffness=100.0):
    """
    Simulates the stiffness vs decay rate trade-off.
    Constraint: Efficiency < 95% (thermal loss included).
    """
    # Energy conversion: Decay generates phonons affecting stiffness
    # k = base_stiffness / (1 + alpha * R)
    alpha = 0.05
    stiffness = base_stiffness / (1 + alpha * isotope_decay_rate)
    
    # Energy output (Work done by antenna expansion)
    # E_out = (1/2 * k * x^2) * efficiency
    efficiency = 0.85
    energy_in = isotope_decay_rate * 10.0 # Energy per decay unit
    energy_out = min(energy_in * efficiency, 0.5 * stiffness * 0.1**2)
    
    return stiffness, energy_out

# Numerical Sweep Table
data = []
for r in np.linspace(1, 10, 6):
    k, e = simulate_meta_device(r)
    data.append({"Decay_Rate": r, "Effective_Stiffness": k, "Energy_Out": e})

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Validation of Conservation
assert all(df['Energy_Out'] <= 100.0), "Energy conservation violated"
assert all(df['Energy_Out'] / (df['Decay_Rate'] * 10.0 + 1e-9) <= 0.95), "Efficiency exceeded"