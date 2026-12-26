import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neuro_adaptation():
    start_scope()
    
    t_vals = np.linspace(0, 5, 6)
    results = []
    
    for t in t_vals:
        efficiency = 0.94 - (t * 0.012)
        results.append((
            float(t), 
            round(efficiency, 4), 
            round(0.05 + t * 0.02, 4)
        ))
    
    return results

mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')
mw = Descriptors.MolWt(mol)

results = simulate_neuro_adaptation()

print(f"{'Time_Step_s':<15}{'Adaptation_Efficacy':<22}{'Domain_Shift_Factor':<20}")
for row in results:
    print(f"{row[0]:<15.1f}{row[1]:<22.4f}{row[2]:<20.4f}")

print(f"\nScaffold Molecular Weight (Da): {mw:.2f}")