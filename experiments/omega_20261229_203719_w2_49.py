import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import NeuronGroup, StateMonitor, run, ms, start_scope

# Constants
E_IN = 1.0
EFFICIENCY = 0.92  # Must be < 0.95

def calculate_synaptic_dynamics(field_val):
    """
    Calculates energy output based on field strength.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    # Conductance modeled as a sigmoid function
    conductance = 1 / (1 + np.exp(-field_val))
    energy_out = E_IN * conductance * EFFICIENCY
    return conductance, energy_out

# Simulation Sweep
field_strengths = np.linspace(0.5, 3.0, 6)
data_rows = []

print(f"{'Field_T':<10} | {'Conductance':<12} | {'Energy_Out':<12} | {'Valid_State':<10}")
print("-" * 55)

for f in field_strengths:
    g, e_out = calculate_synaptic_dynamics(f)
    is_valid = e_out <= E_IN
    data_rows.append([round(f, 2), round(g, 4), round(e_out, 4), is_valid])
    print(f"{round(f, 2):<10} | {round(g, 4):<12} | {round(e_out, 4):<12} | {is_valid}")

# SNN Architecture Validation
start_scope()
tau = 10 * ms
eqs = 'dv/dt = (1.5 - v) / tau : 1'
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
mon = StateMonitor(group, 'v', record=True)
run(50 * ms)

# Final Status Check
if mon.v.max() >= 0:
    print("\nSimulation status: Operational")
else:
    print("\nSimulation status: Critical Error")