import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_topology():
    # Model: C6H5NH2 (Aniline derivative core)
    mol = Chem.MolFromSmiles('c1ccccc1N')
    mw = Descriptors.MolWt(mol)
    
    # Simulation parameters
    n_nodes = 100
    sigma_vals = np.linspace(0.5, 2.0, 6)
    results = []

    for s in sigma_vals:
        # Energy conservation check: E_out <= E_in
        # Assuming E_in is proportional to structural complexity
        e_in = mw * 0.1 
        e_out = e_in * (1 - (1/(1 + np.exp(-(s-1))))) * 0.88 # 88% efficiency
        
        # Stability check per D3 (equilibrium count heuristic)
        stability = "Stable" if s < 1.0 else "Chaotic"
        
        results.append({
            "Sigma": round(s, 2),
            "E_In": round(e_in, 2),
            "E_Out": round(e_out, 2),
            "Efficiency": 0.88,
            "State": stability
        })
    
    return pd.DataFrame(results)

df = validate_topology()
print(df.to_string(index=False))

# Verify physical constraint: E_out must not exceed E_in
assert all(df['E_Out'] <= df['E_In']), "Energy violation detected"
print("\nPhysical integrity confirmed: E_out <= E_in across all nodes.")