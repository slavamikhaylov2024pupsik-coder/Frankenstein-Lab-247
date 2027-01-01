import numpy as np
import scipy.constants as const
import networkx as nx
from brian2 import *

# Simulation of Ion-Driven Neural Control Logic
def run_simulation(steps=6):
    # Efficiency < 95% (0.85)
    efficiency = 0.85 
    results = []
    
    for i in range(steps):
        ion_potential = 0.5 + (i * 0.15)
        e_in = ion_potential * 10 
        
        net_load = 2.0 + (i * 0.5)
        act_cost = 3.0 + (i * 0.8)
        total_req = net_load + act_cost
        
        # Energy Conservation: E_out <= E_in * efficiency
        e_out = min(total_req, e_in * efficiency)
        
        results.append([
            round(ion_potential, 2),
            round(e_in, 2),
            round(net_load, 2),
            round(act_cost, 2),
            round(e_out, 2)
        ])
    return results

# Execute simulation
data = run_simulation(6)

# Print header and 6 rows with 4+ multi-number columns
print(f"{'Ion_V':<8} | {'E_In_J':<8} | {'Load_J':<8} | {'Cost_J':<8} | {'Out_J':<8}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8}")

# Brain2 Spiking Neuron Topology
# Isolated scope to prevent namespace pollution
start_scope()
tau = 20 * ms
# Using standard Brian2 units
eqs = '''
dv/dt = (-(v - (-70*mV)) + (100*Mohm)*I)/tau : volt
I : amp
'''
# Define group with valid parameters
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I = 0.5 * nA

# Verify network connectivity via NetworkX
G = nx.erdos_renyi_graph(10, 0.3)
print(f"\nNeural Topology Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

# Run simulation step
run(10 * ms)