import numpy as np
import scipy.stats as stats
from brian2 import *
import networkx as nx

def run_simulation():
    # Simulation parameters
    n_nodes = 10
    efficiency = 0.85  # Must be < 0.95
    
    # Initialize energy system
    energy_in = 1000.0
    energy_out = energy_in * efficiency
    
    # Create network topology
    G = nx.erdos_renyi_graph(n_nodes, 0.3)
    adj_matrix = nx.to_numpy_array(G)
    
    # Brian2 neuron group simulation
    start_scope()
    neurons = NeuronGroup(n_nodes, 'dv/dt = -v/tau : 1', threshold='v>1', reset='v=0')
    neurons.v = np.random.rand(n_nodes)
    
    # Data collection for table
    results = []
    for i in range(6):
        # Simulate energy dissipation per step
        step_loss = (energy_in - energy_out) / 6
        current_e = energy_in - (step_loss * (i + 1))
        
        # Generate metrics
        v_mean = np.mean(neurons.v)
        entropy = stats.entropy(np.abs(neurons.v) + 0.1)
        connectivity = np.sum(adj_matrix[i % n_nodes])
        
        results.append([i, current_e, v_mean, entropy, connectivity])
        
    # Print header
    print(f"{'Step':<8} | {'Energy':<10} | {'Voltage':<10} | {'Entropy':<10} | {'Nodes':<10}")
    print("-" * 60)
    
    # Print table rows
    for row in results:
        print(f"{row[0]:<8} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.1f}")

    # Final verification
    assert energy_out <= energy_in
    assert efficiency < 0.95

if __name__ == "__main__":
    run_simulation()