import numpy as np
import networkx as nx

# Simulation parameters for the aging-to-energy cycle
time_steps = 100
degradation_rate = 0.02
energy_harvested = []
membrane_stiffness = []

# Logic: Degradation (A) provides conductivity (Non-A)
# Efficiency < 95% due to entropy loss in redox cycles
for t in range(time_steps):
    deg = 1 - np.exp(-degradation_rate * t)
    efficiency = 0.94 * (1 - (0.1 * deg)) 
    energy_harvested.append(100 * deg * efficiency)
    membrane_stiffness.append(1.0 - (0.5 * deg))

cycles = list(range(1, 7))
deg_indices = [np.round(d, 3) for d in np.linspace(0.1, 0.6, 6)]
eff_percents = [np.round(94 * (1 - 0.1*i), 2) for i in np.linspace(0.1, 0.6, 6)]
energy_outputs = [np.round(e, 2) for e in energy_harvested[:6]]
rigidities = [np.round(s, 2) for s in membrane_stiffness[:6]]
spike_rates = [int(np.random.randint(10, 50)) for _ in range(6)]

print(f"{'Cycle':<8} {'Deg_Index':<12} {'Eff_%':<10} {'Energy_mW':<12} {'Rigidity':<10} {'Spike_Rate':<10}")
print("-" * 62)
for i in range(6):
    print(f"{cycles[i]:<8} {deg_indices[i]:<12} {eff_percents[i]:<10} {energy_outputs[i]:<12} {rigidities[i]:<10} {spike_rates[i]:<10}")

# Network representation of the stabilized degradation unit
G = nx.cycle_graph(6)
print(f"\nStabilized Molecule Network Nodes: {G.number_of_nodes()}")
stabilized_unit = "C1=CC=C(C=C1)C(=O)OCCCOC(=O)C2=CC=CC=C2"
print(f"Stabilized Molecule SMILES: {stabilized_unit}")