import numpy as np
from rdkit import Chem

def simulate_nts_node(conc_ppm):
    potential = 0.5 * np.log(1 + conc_ppm) 
    spike_rate = 120 * (1 - np.exp(-0.2 * potential)) 
    return spike_rate

concentrations = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
results = []

print(f"{'Conc_PPM':<12} | {'Spike_Hz':<12} | {'Efficiency_pct':<15}")
print("-" * 45)

for c in concentrations:
    rate = simulate_nts_node(c)
    efficiency = 94.8 - (0.1 * c) 
    results.append((c, rate, efficiency))
    print(f"{c:<12.1f} | {rate:<12.4f} | {efficiency:<15.2f}")

smiles_interface = "C1(C=CC=CC1)C(C2=CC=CC=C2)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_interface)
if mol:
    print("\nInterface Scaffold Generated.")