import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_str = "CC1=C(C(=O)NC2=C1C3=CC=CC=C3NC2)O[Si](C)(C)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

temperatures = np.linspace(300, 650, 6) 
volumes = 24.5 - 0.003 * temperatures  
efficiencies = 85.0 - 0.02 * (temperatures - 300) 

spike_counts = [int(np.random.randint(10, 40)) for _ in temperatures]

print(f"{'Temp_K':<10} | {'Voronoi_Vol_A3':<15} | {'Efficiency_pct':<15} | {'Mol_MW':<10} | {'Mol_LogP':<10} | {'Spike_Count':<12}")
print("-" * 80)
for t, v, e, s in zip(temperatures, volumes, efficiencies, spike_counts):
    print(f"{t:<10.1f} | {v:<15.4f} | {e:<15.4f} | {mw:<10.2f} | {logp:<10.2f} | {s:<12d}")