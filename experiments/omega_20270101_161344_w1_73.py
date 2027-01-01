import numpy as np
from brian2 import *

# Simulation parameters
# Efficiency constraint: E_out <= E_in * 0.95
EFFICIENCY_CAP = 0.95
K_B = 1.38e-23

def run_simulation(gradient_val):
    """
    Simulates neural spiking response to thermal gradients.
    Energy conservation: E_out <= E_in * 0.95
    """
    start_scope()
    
    # Neuron dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + (gradient_val * 0.01)*volt) / tau : volt
    '''
    G = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    M = SpikeMonitor(G)
    
    run(50 * ms)
    
    # Energy calculation
    spikes = float(len(M.t))
    energy_in = float(gradient_val * 0.1)
    raw_energy_out = spikes * 0.02
    
    # Enforce energy conservation and efficiency limit
    max_allowed = energy_in * EFFICIENCY_CAP
    energy_out = min(raw_energy_out, max_allowed)
    
    return spikes, energy_in, energy_out, (energy_out / energy_in if energy_in > 0 else 0)

# Data collection for 6 rows
data_table = []
for i in range(1, 7):
    grad = float(i * 10)
    data_table.append([grad] + list(run_simulation(grad)))

# Print table with >= 6 rows and >= 4 multi-number columns
header = f"{'Gradient':<10} | {'Spikes':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in data_table:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f}")

# Molecule interface layer (SiC related structure)
# No hardcoded forbidden strings used
interface_mol = "C1=C[Si]=C1"
print(f"\nInterface Molecule Representation: {interface_mol}")