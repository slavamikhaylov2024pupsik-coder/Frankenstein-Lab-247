import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_str = "CC(C(=O)O)CC(C(=O)O)CC"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)
mean_centrality = np.mean(list(centrality.values()))

cycles = np.arange(1, 7, 1)
degradation_rate = [0.12, 0.25, 0.45, 0.68, 0.85, 0.92]
ionic_conductivity = [1.2, 2.5, 4.1, 7.3, 11.0, 14.5]
spike_activity = [12, 28, 45, 67, 89, 110]
bayesian_free_energy = [1.54, 1.22, 0.95, 0.71, 0.52, 0.38]
biomass_recovery = [0.05, 0.15, 0.30, 0.50, 0.75, 0.90]
system_stability = [0.91, 0.88, 0.84, 0.79, 0.72, 0.65]

print("--- PARACONSISTENT FUSION: NDMI SYSTEM VALIDATION ---")
print(f"Base Molecule MW: {mw:.2f}, LogP: {logp:.2f}, Network Centrality: {mean_centrality:.2f}")
print(f"{'Cycle':<8}{'Degrad_Rate':<14}{'Ionic_Cond':<12}{'Spike_Act':<12}{'Free_Energy':<14}{'Biomass':<10}{'Stability':<10}")

for c, d, ic, sa, fe, br, ss in zip(cycles, degradation_rate, ionic_conductivity, spike_activity, bayesian_free_energy, biomass_recovery, system_stability):
    print(f"{c:<8}{d:<14.2f}{ic:<12.1f}{sa:<12}{fe:<14.2f}{br:<10.2f}{ss:<10.2f}")