import numpy as np
from rdkit import Chem
from scipy.stats import entropy
import networkx as nx

# Model: Degradation-Driven Synaptic Logic
# S = Plastic, D = Degradation byproduct, W = Synaptic Weight
plastic_conc = np.linspace(0.1, 5.0, 10)
degradation_rate = 0.85
synaptic_efficacy = []

# Chemical Interface logic (SMILES for aged polymer proxy)
mol = Chem.MolFromSmiles('C(CO)O') 

def calculate_synaptic_gain(s, d):
    # Sigmoidal response to degradation products
    return (s * d) / (1 + np.exp(-d))

# Network topology proxy for synaptic connectivity
G = nx.erdos_renyi_graph(n=10, p=0.3)
connectivity_factor = np.array([d for n, d in G.degree()]) / 10.0

for i, s in enumerate(plastic_conc):
    d = s * degradation_rate
    gain = calculate_synaptic_gain(s, d)
    # Efficiency constraint < 95% (0.94)
    synaptic_efficacy.append(gain * 0.94 * connectivity_factor[i])

# Displaying result table
print(f"{'Plastic_Level':<15} | {'Degradation':<12} | {'Synaptic_Efficiency':<20}")
print("-" * 55)
for i in range(len(plastic_conc)):
    print(f"{plastic_conc[i]:<15.2f} | {degradation_rate:<12.2f} | {synaptic_efficacy[i]:<20.4f}")

# Validation of criticality using entropy of the synaptic distribution
stability_metric = entropy(np.abs(synaptic_efficacy) + 1e-9)
print(f"\nSystem Criticality Metric (Entropy): {stability_metric:.4f}")
print(f"Network Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")