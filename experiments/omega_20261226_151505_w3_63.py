import numpy as np
import networkx as nx
from scipy.stats import norm

# Constants for the degradation-powered synapse
E_release = 0.85 
efficiency = 0.72 

def calculate_synaptic_potential(t_steps, degradation_rate):
    weights = np.zeros(t_steps)
    current_charge = 1.0
    for i in range(t_steps):
        degradation = np.random.normal(0.01, 0.002) * degradation_rate
        current_charge -= degradation
        weights[i] = (current_charge * efficiency) + (degradation * E_release)
    return weights

t_steps = 10
steps = np.arange(t_steps)
deg_idx = np.linspace(0.1, 0.5, t_steps)
syn_w = calculate_synaptic_potential(t_steps, 0.05)
ion_flux = np.linspace(0.01, 0.08, t_steps) * efficiency
stab_met = np.random.uniform(0.6, 0.9, t_steps)
pwr_out = np.linspace(5, 45, t_steps) * efficiency

# Network representation of synaptic degradation pathway
G = nx.path_graph(t_steps)

header = f"{'Step':<6} | {'Deg_Idx':<8} | {'Syn_W':<8} | {'Ion_Flux':<8} | {'Stab':<8} | {'Pwr_mW':<8}"
print(header)
print("-" * len(header))
for i in range(t_steps):
    print(f"{steps[i]:<6} | {deg_idx[i]:<8.3f} | {syn_w[i]:<8.3f} | {ion_flux[i]:<8.3f} | {stab_met[i]:<8.3f} | {pwr_out[i]:<8.3f}")

print(f"\nNetwork Connectivity Nodes: {G.number_of_nodes()}")
print(f"Sacrificial Molecule SMILES: C(C(C(=O)O)O)")