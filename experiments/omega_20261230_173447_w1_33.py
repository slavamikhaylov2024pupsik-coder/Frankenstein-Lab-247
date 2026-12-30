import numpy as np
import pandas as pd

# Physical parameters: E_in (joules), Efficiency (eta), E_out (joules)
# System obeys E_out = E_in * eta where eta < 0.95
def simulate_degradation_cycle(steps=6):
    data = []
    e_in_base = 1.0  # Normalized input energy unit
    eta = 0.92       # Constant efficiency factor below 95%
    
    for i in range(1, steps + 1):
        # Entropy-driven degradation factor (increases with cycle index)
        degradation = 0.05 * i
        e_in = e_in_base * (1 + degradation)
        e_out = e_in * eta
        
        # Energy conservation check: E_out <= E_in
        if e_out > e_in:
            e_out = e_in * 0.95
            
        data.append({
            "Cycle": i,
            "Degradation_Index": round(degradation, 2),
            "E_Input": round(e_in, 4),
            "E_Output": round(e_out, 4),
            "Efficiency": round(e_out / e_in, 3),
            "Stability_State": "RIGID" if i % 2 == 0 else "FLUID"
        })
    
    return pd.DataFrame(data)

# Validation Sweep
results = simulate_degradation_cycle(6)
print(results.to_string(index=False))

# SMILES representation of the core ligand core (Huperzine A derivative)
# C12H14N2O
smiles_core = "CC1=C2C(C(=O)CC1)C3=CC=CC=C3N2" 
print(f"\nCore Molecular Component: {smiles_core}")