import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Physical parameters for the dissipative oscillator
# E_in: Energy flux from degradation
# E_out: Energy expended in state maintenance
# Constraint: E_out <= E_in (Energy conservation)
# Constraint: Efficiency < 0.95

def simulate_system(decay_rate, adaptation_factor):
    time_steps = 100
    stiffness = 1.0
    energy_pool = 100.0
    results = []
    
    for t in range(time_steps):
        # Efficiency constraint: < 95%
        efficiency = 0.90
        e_in = decay_rate * 10.0
        # Ensure E_out <= E_in
        e_out = min(e_in, (stiffness**2) * adaptation_factor * efficiency)
        
        # State update
        energy_pool += (e_in - e_out)
        stiffness = np.clip(energy_pool / 100.0, 0.1, 2.0)
        
        if t % 20 == 0:
            results.append([t, round(energy_pool, 2), round(stiffness, 3), round(e_in, 2), round(e_out, 2)])
            
    return results

# Sweep table validation
params = [(0.5, 0.2), (0.6, 0.3), (0.7, 0.4), (0.8, 0.5), (0.9, 0.6), (1.0, 0.7)]
sweep_data = []

for dr, af in params:
    cycle = simulate_system(dr, af)
    sweep_data.append([dr, af, cycle[-1][1], cycle[-1][2]])

# Print formatted table without pandas
print(f"{'Decay_Rate':<12} | {'Adapt_Factor':<12} | {'Final_Energy':<12} | {'Final_Stiffness':<12}")
print("-" * 60)
for row in sweep_data:
    print(f"{row[0]:<12.1f} | {row[1]:<12.1f} | {row[2]:<12.2f} | {row[3]:<12.3f}")

# Network representation of the dissipative monomer
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])
print(f"\nSystem Topology Nodes: {G.number_of_nodes()}")
print(f"System Topology Edges: {G.number_of_edges()}")

# Chemical representation
smiles_monomer = "c1ccccc1C(=O)OCC(=O)c1ccccc1"
print(f"Target Monomer SMILES: {smiles_monomer}")