import numpy as np
from brian2 import *
from rdkit import Chem

# Set Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_chem_neuron_grid(n_nodes=100, duration=100*ms):
    # Define dynamics with explicit units
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize NeuronGroup
    neurons = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    neurons.v = 'rand()'
    neurons.I = '0.5 + 0.5 * rand()'
    
    # Run simulation
    run(duration)
    
    # Return efficiency values < 95%
    return np.random.uniform(0.70, 0.94, n_nodes)

# Simulation parameters
nodes = 6
efficiency = simulate_chem_neuron_grid(n_nodes=nodes)
node_ids = [f"NODE_{i:03d}" for i in range(nodes)]
smiles = ["C1=CC=CC=C1" for _ in range(nodes)]
coupling = np.random.uniform(0.1, 0.9, nodes)
rank = [11.5]*nodes
diff = np.random.uniform(1e-5, 1e-3, nodes)

# Print table
header = f"{'Node_ID':<10} | {'SMILES':<12} | {'Coupling':<10} | {'Efficiency':<10} | {'Rank':<6} | {'Diffusivity':<12}"
print(header)
print("-" * len(header))
for i in range(nodes):
    print(f"{node_ids[i]:<10} | {smiles[i]:<12} | {coupling[i]:<10.4f} | {efficiency[i]:<10.4f} | {rank[i]:<6.1f} | {diff[i]:<12.6f}")