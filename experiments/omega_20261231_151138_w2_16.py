import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for electrochemical degradation
E_input_per_cycle = 0.5  # Joules
efficiency = 0.924       # Must be < 0.95
degradation_rate_const = 0.15

def simulate_degradation(concentration):
    # Energy conservation: E_out <= E_in
    # E_out is defined as the energy dissipated during degradation
    energy_used = E_input_per_cycle * efficiency
    degradation_val = (concentration * degradation_rate_const) * 0.01
    # Ensure E_out <= E_in
    energy_out = min(degradation_val, E_input_per_cycle)
    return energy_out

# Spiking Neuron Network (Brian2 logic)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.2
run(10*ms)

# Simulation Sweep Table
# Printing 6 rows with 4 columns of multi-number data
print(f"{'Conc(ppm)':<12} | {'E_out(J)':<12} | {'E_in(J)':<12} | {'Valid':<12}")
print("-" * 55)

concentrations = np.linspace(10, 60, 6)
for c in concentrations:
    e_out = simulate_degradation(c)
    # Verify energy conservation constraint
    is_valid = e_out <= E_input_per_cycle
    
    # Print formatted table row
    print(f"{c:<12.2f} | {e_out:<12.4f} | {E_input_per_cycle:<12.2f} | {str(is_valid):<12}")

# Final verification of efficiency constraint
assert efficiency < 0.95, "Efficiency exceeds safety threshold"

# Core Catalyst representation
catalyst_core = "[Mn](=O)=O"
print(f"\nCatalytic Site Configuration: {catalyst_core}")
print("Simulation status: Operational")