import numpy as np
import pandas as pd

# Physical constants and constraints
E_IN_MAX = 100.0  # J/cm^2
EFFICIENCY = 0.85
DT = 0.1

def simulate_cycle(degradation_rate):
    """
    Model: E_out = E_in * EFFICIENCY - Loss_due_to_entropy
    Cycles between Rigid (R) and Fluid (F) states.
    """
    # E_out <= E_in * 0.85
    energy_in = np.linspace(10, E_IN_MAX, 6)
    states = []
    
    for ein in energy_in:
        # Potential energy stored in molecular bonds
        e_out = ein * EFFICIENCY - (degradation_rate * 0.1)
        # Structural state: 0 (Fluid) to 1 (Rigid)
        state_index = np.clip((e_out / ein), 0, 1)
        states.append({
            "E_In": round(ein, 2),
            "E_Out": round(e_out, 2),
            "Degradation": round(degradation_rate, 4),
            "State_Rigidity": round(state_index, 4),
            "Efficiency": round(e_out / ein, 4),
            "Valid": e_out <= (ein * EFFICIENCY)
        })
    return states

# Generate sweep table
results = simulate_cycle(0.05)
df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES representation of the functionalized monomer (cross-linker)
# Representative: Ethylene-co-vinyl acetate derivative for UV-sensitivity
# SMILES: CC(C(=O)OCC)=C.CC(O)C(=O)O
smiles_monomer = "CC(C(=O)OCC)=C.CC(O)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_monomer}")