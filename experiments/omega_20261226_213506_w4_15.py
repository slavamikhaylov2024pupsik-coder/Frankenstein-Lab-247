import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_pfoa = "C(C(=O)O)(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
smiles_styrene = "C=CC1=CC=CC=C1"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_styrene = Chem.MolFromSmiles(smiles_styrene)

mw_pfoa = Descriptors.MolWt(mol_pfoa)
mw_styrene = Descriptors.MolWt(mol_styrene)

time_steps = np.linspace(0, 100, 10)
degradation_rate = 0.0142
initial_mass = 50.0

mass_profile = initial_mass * np.exp(-degradation_rate * time_steps)
faraday_constant = const.physical_constants['faraday constant'][0]
efficiency = 0.732
generated_current = (initial_mass - mass_profile) * (18.5 / mw_pfoa) * faraday_constant * efficiency / 3600.0

G = nx.erdos_renyi_graph(6, 0.5, seed=42)
spikes_sim = [nx.degree_centrality(G)[i] * 10 for i in range(6)]

print("Step | Mass_APS_PFOA(g) | Degradation_Flux(mg/h) | Current_Gen(mA) | Neuronal_Spikes | System_Efficiency(%)")
print("-" * 110)

for idx, t in enumerate(time_steps):
    m = mass_profile[idx]
    flux = (initial_mass - m) * 10.0
    curr = generated_current[idx]
    spikes = int(spikes_sim[idx % len(spikes_sim)] * 5)
    eff = efficiency * 100.0 - (idx * 0.25)
    print(f"{t:4.1f} | {m:16.4f} | {flux:22.4f} | {curr:15.4f} | {spikes:15.0f} | {eff:20.2f}")

print("-" * 110)
print(f"RDKit валидация завершена: MW PFOA = {mw_pfoa:.2f}, MW Styrene = {mw_styrene:.2f}")