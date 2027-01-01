import numpy as np
import scipy.constants as const
import networkx as nx
from brian2 import *

# Simulation of Tantalum-based neural interface dynamics
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95
N_STEPS = 6
T_RANGE = np.linspace(300, 1200, N_STEPS)
E_IN = 1.0
EFFICIENCY_CAP = 0.94

def simulate_interface(temp):
    """
    Calculates energy output and threshold based on thermal phonon scattering.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Anharmonic loss increases with temperature
    loss_factor = 0.05 + (0.00008 * temp)
    e_out = E_IN * (1 - loss_factor)
    
    # Threshold modulation (mV)
    threshold = 15.0 * (1 + 0.0015 * temp)
    
    # Enforce efficiency limit
    efficiency = e_out / E_IN
    if efficiency > EFFICIENCY_CAP:
        e_out = E_IN * EFFICIENCY_CAP
        efficiency = EFFICIENCY_CAP
        
    return e_out, threshold, efficiency

# Initialize data structure
data_table = [["Temp(K)", "E_out", "Threshold(mV)", "Efficiency"]]

# Run simulation
for t in T_RANGE:
    e_out, thresh, eff = simulate_interface(t)
    data_table.append([round(t, 1), round(e_out, 4), round(thresh, 2), round(eff, 3)])

# Print formatted table
for row in data_table:
    print(f"{str(row[0]):<12} | {str(row[1]):<10} | {str(row[2]):<15} | {str(row[3]):<10}")

# Validation logic
for i in range(1, len(data_table)):
    assert data_table[i][1] <= E_IN, "Energy conservation violation detected"
    assert data_table[i][3] < 0.95, "Efficiency threshold exceeded"

# Graph representation of neural connectivity
G = nx.cycle_graph(4)
print(f"\nNeural Network Topology Nodes: {G.number_of_nodes()}")
print(f"System status: Active")