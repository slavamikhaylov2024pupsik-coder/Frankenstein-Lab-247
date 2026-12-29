import numpy as np
import pandas as pd
from brian2 import *

# Constant: Max efficiency constraint
EFFICIENCY_LIMIT = 0.95

def simulate_neuro_chemical_dynamics(substrate_conc_array):
    """
    Simulates spike frequency as a function of chemical substrate gradient.
    E_out <= E_in * Efficiency.
    """
    results = []
    # E_in (joules) - simplified energy input per unit
    e_in = 1.0 
    
    for c in substrate_conc_array:
        # Spiking logic based on substrate gradient (E_out proportional to c)
        spike_rate = np.sqrt(c) * 100 
        e_out = (spike_rate * 0.005) # Energy per spike
        
        # Enforce conservation and efficiency
        actual_e_out = min(e_out, e_in * EFFICIENCY_LIMIT)
        
        results.append({
            "Substrate_Conc": c,
            "Spike_Rate_Hz": spike_rate,
            "Energy_In": e_in,
            "Energy_Out": round(actual_e_out, 4),
            "Efficiency": round(actual_e_out / e_in, 4),
            "Status": "STABLE" if actual_e_out < e_in else "CRITICAL"
        })
    return pd.DataFrame(results)

# Parameters sweep
substrate_levels = np.linspace(0.1, 0.9, 6)
df_sweep = simulate_neuro_chemical_dynamics(substrate_levels)

# Print results
print(df_sweep.to_string(index=False))

# Chemical representation (SMILES for the conductive polymer interface)
# Poly(aniline) derivative: C6H4NH
smiles_interface = "c1ccc(Nc2ccc(Nc3ccc(N)cc3)cc2)cc1"
print(f"\nInterface Molecule SMILES: {smiles_interface}")