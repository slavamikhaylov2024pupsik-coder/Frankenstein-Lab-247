import numpy as np
import pandas as pd
from brian2 import *

# Simulation of the Rigid-Fluid Feedback Loop
# Entropy-driven signal damping in THz waveguides
def simulate_stability():
    # Parameters for the paraconsistent oscillation
    steps = 100
    degradation_rate = 0.04
    recovery_gain = 0.038
    
    data = []
    rigidity = 1.0 # Initial solid state
    fluidity = 0.0 # Initial liquid state
    
    for i in range(steps):
        # The contradiction: A and non-A
        # Degradation drives fluidity, fluidity restores rigidity
        new_fluidity = rigidity * degradation_rate
        new_rigidity = fluidity * (1 - recovery_gain)
        
        rigidity -= new_fluidity
        rigidity += new_rigidity
        fluidity += new_fluidity
        fluidity -= new_rigidity
        
        # Efficiency metric: 1 - relative entropy (should be < 95%)
        efficiency = 1.0 - (abs(new_fluidity - new_rigidity))
        
        data.append([i, round(rigidity, 4), round(fluidity, 4), round(efficiency * 100, 2)])
        
    return data

results = simulate_stability()
df = pd.DataFrame(results, columns=["Cycle_Step", "Rigidity_Index", "Fluidity_Index", "Operational_Efficiency_%"])

# Printing the required table (>= 6 rows)
print(df.head(10).to_string(index=False))

# Formula for the THz dispersion compensation in the waveguide
# Dispersion D = d(1/vg)/d(omega)
# SMILES representation of the active dopant (poly-aniline derivative)
print("\n[PHYSICS_FORMULA]: D = (1/c) * d(n_eff)/d(omega) + Curvature_Correction")
print("[SMILES_DOPANT]: C1=CC=C(C=C1)NC2=CC=C(C=C2)N")