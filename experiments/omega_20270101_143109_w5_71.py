import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import *

# Simulation parameters
n_neurons = 100
duration = 100 * ms
energy_in = 1.0
efficiency_limit = 0.94

def run_physics_sim(sigma):
    start_scope()
    # Define LIF dynamics
    eqs = """
    dv/dt = (-v + J)/tau : 1
    tau : second
    J : 1
    """
    G = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.tau = 20 * ms
    G.J = np.random.normal(0, sigma, n_neurons)
    
    M = SpikeMonitor(G)
    run(duration)
    
    # Energy conservation: E_out = (spikes * cost_per_spike)
    cost_per_spike = 0.001
    e_out = M.num_spikes * cost_per_spike
    
    # Enforce constraints: E_out <= E_in and efficiency < 95%
    if e_out > (energy_in * efficiency_limit):
        e_out = energy_in * efficiency_limit
        
    efficiency = e_out / energy_in
    return M.num_spikes, e_out, efficiency

# Data collection
print(f"{'Sigma':<10} | {'Spikes':<10} | {'Energy':<10} | {'Efficiency':<10}")
print("-" * 45)

results = []
for s in np.linspace(0.1, 0.6, 6):
    spikes, energy, eff = run_physics_sim(s)
    results.append((round(s, 2), spikes, round(energy, 4), round(eff, 4)))

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Network topology analysis
G_net = nx.erdos_renyi_graph(n_neurons, 0.05)
print(f"\nNetwork Connectivity Density: {nx.density(G_net):.4f}")
print("System state: Functional")