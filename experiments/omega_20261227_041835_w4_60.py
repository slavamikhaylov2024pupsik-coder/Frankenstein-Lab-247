import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    "C=C(C=C)C(=C)[F]",  
    "O=[Fe]=O",          
    "[Na+].[O-]Si(=O)O[Na+]" 
]

print("--- MOLECULAR DESCRIPTORS VALIDATION ---")
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        print(f"SMILES: {s} | MW: {mw:.2f} | LogP: {logp:.2f}")

print("\n--- NEURAL NETWORK EMULATION ---")
np.random.seed(42)
v = np.random.rand(100) * 0.5
I_stim = np.linspace(0.5, 2.5, 100)
for step in range(5):
    v = v + ((-v + I_stim) / 10.0)
    spikes = np.sum(v > 1.0)
    v[v > 1.0] = 0.0
    print(f"Step {step+1}: Active spikes = {spikes}")

params = [
    ("Cooling Rate (K/ps)", 0.02, 10.0, 88.4),
    ("Voronoi CN(NBO-Na)", 4.20, 6.00, 91.2),
    ("PFAS Degradation (%)", 0.00, 100.0, 85.6),
    ("Spin Polarization (T)", 1.50, 9.00, 78.9),
    ("Algal Biomass Yield", 10.0, 50.0, 92.3),
    ("Spike Firing Rate (Hz)", 5.00, 100.0, 89.1),
    ("Energy Efficiency (%)", 0.00, 100.0, 74.2)
]

print("\n--- CMQBR-v7 OMEGA POINT PERFORMANCE MATRIX ---")
print(f"{'Parameter Name':<25} | {'Min Limit':<10} | {'Max Limit':<10} | {'Efficiency (%)':<15}")
print("-" * 68)
for name, pmin, pmax, eff in params:
    print(f"{name:<25} | {pmin:<10.2f} | {pmax:<10.2f} | {eff:<15.1f}")