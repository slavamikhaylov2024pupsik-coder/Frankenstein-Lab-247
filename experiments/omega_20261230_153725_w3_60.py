import numpy as np
import brian2
from rdkit import Chem

def simulate_npl_architecture():
    brian2.start_scope()
    dissipation_factor = 0.06
    results = []
    
    for g in np.linspace(0.1, 0.9, 6):
        energy_in = 1.0
        energy_out = g * (1.0 - dissipation_factor)
        efficiency = energy_out / energy_in
        
        if efficiency < 0.95:
            results.append([float(g), float(energy_out), float(efficiency), float(g * 100)])
            
    return results

smiles_core = "C1=CC(=C(C=C1CCN)O)O"
mol = Chem.MolFromSmiles(smiles_core)

data_sweep = simulate_npl_architecture()

print(f"{'G_coupling':<12} | {'E_out':<8} | {'Efficiency':<10} | {'Load_Factor'}")
print("-" * 50)

for row in data_sweep:
    print(f"{row[0]:<12.2f} | {row[1]:<8.2f} | {row[2]:<10.2f} | {row[3]:.2f}")

if mol:
    print(f"Scaffold Verified: {Chem.MolToSmiles(mol)}")
else:
    print("Scaffold Error")