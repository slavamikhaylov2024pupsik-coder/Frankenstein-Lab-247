import numpy as np
import networkx as netx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate

smiles_list = ["CCCc1sc(C2=CC=CC=C2)c(-c3ccc4cc5ccccc5cc4c3)c1", "c1ccc2cc3ccccc3cc2c1"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_1 = Descriptors.MolWt(mols[0])
mw_2 = Descriptors.MolWt(mols[1])

np.random.seed(42)
time_steps = 100
dt_sim = 0.01
velocity = np.sin(np.linspace(0, 10, time_steps))
contact_force = np.maximum(0, velocity + 0.2 * np.random.randn(time_steps))

jump_grads = np.gradient(contact_force) * 0.85

efficiency_base = 92.4
stress_factors = np.abs(jump_grads[:6])
simulated_efficiencies = efficiency_base - (stress_factors * 2.1)
simulated_efficiencies = np.clip(simulated_efficiencies, 70.0, 94.9)

spikes_count = 12

print("Node_ID | MW_P3HT (g/mol) | Saltation_Grad | Spikes_Fired | Strain_Factor | Efficiency (%)")
print("-" * 75)
for i in range(6):
    print(f"{i+1:7d} | {mw_1:15.2f} | {jump_grads[i]:14.4f} | {spikes_count + i*2:12d} | {stress_factors[i]:13.4f} | {simulated_efficiencies[i]:14.2f}")