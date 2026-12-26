import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for Huperzine A
huperzine_a_smiles = "C[C@@]12CC=C3[C@H](C1)C(=O)C=C(C3=N2)C"
mol = Chem.MolFromSmiles(huperzine_a_smiles)
mw = Descriptors.MolWt(mol)

# Physics parameters: Degradation (D) vs Rigidity (R)
def simulate_stability(n_steps=6):
    data = []
    # k_deg: degradation rate, k_syn: synthesis rate
    k_deg = np.linspace(0.1, 0.5, n_steps)
    
    for i in range(n_steps):
        # Efficiency < 95% due to entropy loss in degradation cycle
        efficiency = 0.94 - (k_deg[i] * 0.15)
        rigidity = 1.0 - k_deg[i]
        fluidity = k_deg[i] * 1.2
        latency = 10.0 / (rigidity + 0.1)
        
        data.append([k_deg[i], efficiency, rigidity, fluidity, latency, mw])
    
    df = pd.DataFrame(data, columns=['k_deg', 'efficiency', 'rigidity', 'fluidity', 'latency', 'mol_weight'])
    return df

results = simulate_stability()
print(results.to_string(index=False))

# Formula representation of the cycle
# Cycle: [Polymer_Rigid] -> (d/dt) -> [Huperzine_A_Free] -> [Neural_Fluidity] -> [Polymer_Rigid]
# Physics: dR/dt = -k*R + S; dF/dt = k*R - S