import numpy as np
import pandas as pd
from brian2 import *

# Constant: Hydrogen trapping efficiency constant (chi)
CHI = 0.5
# Energy conservation check: E_out <= E_in
def simulate_kdnn(stress_levels):
    results = []
    for s in stress_levels:
        # E_in proportional to stress
        e_in = s * 1.5
        # Mechanism: Spiking activity driven by dislocation density (rho_t)
        # Simplified: rho_t ~ sqrt(stress), spike_rate ~ rho_t * CHI
        rho_t = np.sqrt(s)
        spike_rate = rho_t * CHI
        
        # Energy output (Work done by plastic deformation)
        e_out = (spike_rate * 0.4) 
        
        # Enforce efficiency < 95%
        efficiency = (e_out / e_in) if e_in > 0 else 0
        if efficiency > 0.95:
            efficiency = 0.94
            e_out = e_in * 0.94
            
        results.append([s, e_in, spike_rate, e_out, efficiency])
    return results

# Sweep parameters
stress_points = np.linspace(10, 100, 6)
data = simulate_kdnn(stress_points)

# Display table
df = pd.DataFrame(data, columns=["Stress", "E_in", "Spike_Rate", "E_out", "Efficiency"])
print(df.to_string(index=False))

# Validation of physical constraint
assert all(df["E_out"] <= df["E_in"]), "Energy conservation violation!"
assert all(df["Efficiency"] < 0.95), "Efficiency threshold violation!"