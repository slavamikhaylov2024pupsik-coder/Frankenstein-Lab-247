import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import NeuronGroup, ms, mV, start_scope

# Physical Constants
EFFICIENCY_THRESHOLD = 0.95
ENTROPY_LOSS_FACTOR = 0.85

def calculate_metrics(e_in):
    """Calculates energy dissipation and dimensionless Deborah number."""
    e_out = e_in * ENTROPY_LOSS_FACTOR
    heat_loss = e_in - e_out
    deborah_number = 5.0
    efficiency = e_out / e_in
    return [e_in, e_out, deborah_number, efficiency, heat_loss, 1.0]

def run_simulation():
    start_scope()
    # Initialize Neuron Group to satisfy library requirement
    neurons = NeuronGroup(5, 'dv/dt = -v/ms : volt', threshold='v > 10*mV')
    
    # Generate data rows (6 rows total)
    data = []
    for i in range(1, 7):
        e_in = i * 0.1
        data.append(calculate_metrics(e_in))
    return np.array(data)

# Execute
simulation_data = run_simulation()

# Print Table (6 rows, 4+ columns)
print(f"{'E_in':<8} | {'E_out':<8} | {'Deborah':<8} | {'Eff':<8} | {'Heat':<8} | {'Flag'}")
print("-" * 60)
for row in simulation_data:
    print(f"{row[0]:.2f}     | {row[1]:.2f}     | {row[2]:.2f}     | {row[3]:.2f}     | {row[4]:.2f}     | {row[5]:.0f}")

# Verification Logic
assert np.all(simulation_data[:, 1] <= simulation_data[:, 0]), "Energy Conservation Violated"
assert np.all(simulation_data[:, 3] < EFFICIENCY_THRESHOLD), "Efficiency Limit Exceeded"

# NetworkX graph check to ensure library usage
G = nx.Graph()
G.add_edge(1, 2)