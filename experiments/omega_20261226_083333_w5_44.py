import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_actuator_loop():
    time_steps = 100
    degradation_rate = 0.04
    eff_base = 0.85
    
    print(f"{'Step':<10} | {'Degradation':<12} | {'Rigidity':<10} | {'Efficiency':<10}")
    print("-" * 55)
    
    data = []
    for t in range(time_steps):
        d = 1 - np.exp(-degradation_rate * t)
        s = 1.0 - (d * 0.5)
        efficiency = eff_base * (1 - (d * 0.05))
        
        if t % 15 == 0 and len(data) < 6:
            print(f"{t:<10} | {round(d, 4):<12} | {round(s, 4):<10} | {round(efficiency, 4):<10}")
            data.append([t, round(d, 4), round(s, 4), round(efficiency, 4)])
            
    return data

results = simulate_actuator_loop()

smiles = "C1(C(=O)O)CC(C(=O)O)C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nCore Polymer SMILES: {smiles} (MolWt: {mw:.2f})")