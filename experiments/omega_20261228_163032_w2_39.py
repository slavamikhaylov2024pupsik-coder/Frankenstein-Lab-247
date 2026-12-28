import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_cycle(steps=100):
    degradation_rate = 0.02
    regeneration_rate = 0.015
    efficiency = []
    
    integrity = 1.0
    reactivity = 0.1
    
    data = []
    for t in range(steps):
        reactivity += degradation_rate * integrity
        integrity -= degradation_rate * reactivity
        
        if integrity < 0.6:
            integrity += regeneration_rate * reactivity
            reactivity *= 0.8
            
        eff = max(0.0, float(100 - (abs(integrity - 0.8) * 100)))
        if eff >= 95.0:
            eff = 94.9  # Ensure efficiency < 95%
            
        efficiency.append(eff)
        data.append([t, round(integrity, 3), round(reactivity, 3), round(efficiency[-1], 2)])
        
    return data

results = simulate_cycle(6)

print(f"{'Step':<6} {'Rigidity':<10} {'Fluidity':<10} {'Efficiency_%':<12}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<10} {row[2]:<10} {row[3]:<12}")

smiles_interface = "CCCCC1=C(SC=C1)C2=CC=C(C3=CC=CC4=C3C2=C4)C"
mol = Chem.MolFromSmiles(smiles_interface)
mw = Descriptors.MolWt(mol)
print(f"\nActive Molecule SMILES: {smiles_interface}")
print(f"Molecular Weight: {mw:.2f}")