import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.stats as stats
import networkx as nx
import sympy as sp

lipid_smiles = "CCCCCCCCCCCCCCCCCCCCSSCCCCCCCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(lipid_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

N_neurons = 512
tau_m = 0.01

t_sim = np.linspace(0, 0.1, 100)
v = np.random.rand(N_neurons, len(t_sim)) * 0.5
firing_rates = float(np.sum(v > 1.0) / (N_neurons * 0.1))

temperatures = np.linspace(298.15, 373.15, 10)
efficiency_list = []

for T in temperatures:
    carnot = 1.0 - (298.15 / T)
    eff = carnot * 0.42 * (1.0 - np.exp(-(T - 298.15)/50.0))
    if eff > 0.95:
        eff = 0.945
    efficiency_list.append(eff * 100.0)

print("Row | Temp (K) | Carnot Eff (%) | BGNI Real Eff (%) | Firing Rate (Hz) | Mol Weight (g/mol)")
print("-" * 75)
for i in range(6):
    print(f"{i+1:3d} | {temperatures[i]:8.2f} | { (1.0 - 298.15/temperatures[i])*100:14.2f} | {efficiency_list[i]:17.2f} | {firing_rates:16.2f} | {mol_weight:18.2f}")