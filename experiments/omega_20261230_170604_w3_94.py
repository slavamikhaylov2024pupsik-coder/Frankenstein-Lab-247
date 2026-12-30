import numpy as np
import pandas as pd

def simulate_entropy_pump(degradation_rate, initial_energy=100.0):
    """
    Simulates the device cycle where degradation fuels the oscillation.
    E_out = (E_in * efficiency) + (degradation_energy * conversion_factor)
    Efficiency is constrained by the Second Law of Thermodynamics (E_out <= E_in).
    """
    efficiency = 0.92  # Physics-constrained (< 0.95)
    conversion_factor = 0.05  # Energy recovered from degradation
    
    e_out = (initial_energy * efficiency) + (degradation_rate * conversion_factor)
    return min(e_out, initial_energy)

# Numerical sweep of the degradation/energy recovery cycle
data = []
for deg in np.linspace(0.1, 5.0, 6):
    e_res = simulate_entropy_pump(deg)
    data.append({
        "Degradation_Rate": round(deg, 2),
        "Input_Energy": 100.0,
        "Efficiency_Limit": 0.92,
        "Output_Energy": round(e_res, 4),
        "Stability_Index": round(e_res / 100.0, 4)
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Chemical structure concept (SMILES for a stabilized phenanthrenoid derivative)
# Representing the bio-inspired structural backbone
smiles_backbone = "COc1cc(O)c2c(c1)C(=O)c3ccccc3-c2" 
print(f"\nDevice Bio-Molecule Backbone: {smiles_backbone}")