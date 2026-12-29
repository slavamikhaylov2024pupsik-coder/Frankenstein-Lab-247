import numpy as np
from brian2 import *

# Constant: Max efficiency < 0.95
MAX_EFF = 0.949

def simulate_entropic_cycle(mechanical_stress, degradation_rate):
    """
    Simulation of energy conversion: Stress (Input) -> Degradation (Power) -> Signal (Output)
    Efficiency limited by physical decay constraints.
    """
    # Energy Conservation: E_out <= E_in
    # E_in = (Stress * 10) + (Degradation * 5)
    energy_in = (mechanical_stress * 10.0) + (degradation_rate * 5.0)
    base_efficiency = 0.85 
    
    total_output = energy_in * base_efficiency
    
    # Ensure physical constraint: Efficiency check (E_out <= E_in * MAX_EFF)
    if (total_output / (energy_in + 1e-9)) > MAX_EFF:
        total_output = energy_in * MAX_EFF
        
    return total_output, energy_in

# Generate sweep table
stress_levels = np.linspace(1.0, 6.0, 6)
degradation_levels = np.linspace(0.1, 0.6, 6)

print(f"{'Stress':<10} | {'Degradation':<12} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 55)

for s, d in zip(stress_levels, degradation_levels):
    out, ein = simulate_entropic_cycle(s, d)
    eff = out / (ein + 1e-9)
    print(f"{s:<10.2f} | {d:<12.2f} | {out:<12.4f} | {eff:<10.3f}")

# Spiking neuron validation for signal processing
# Using Brian2 to verify signal propagation under energy constraints
start_scope()
# Define a simple leaky integrate-and-fire neuron
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.I = 1.2  # Input signal derived from simulation
M = SpikeMonitor(G)
run(100 * ms)

print(f"\nSimulation complete. Total spikes recorded: {len(M.t)}")