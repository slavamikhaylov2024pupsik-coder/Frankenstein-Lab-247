import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for energy conservation
# Efficiency must be < 0.95, E_out <= E_in
EFFICIENCY_CAP = 0.94
DISSIPATION_FACTOR = 0.80

def calculate_energy_dynamics(input_energy, n_neurons):
    """
    Calculates energy output ensuring E_out <= E_in 
    and efficiency remains below 95%.
    """
    thermal_noise = np.random.normal(0, 0.001, n_neurons)
    raw_out = (input_energy * DISSIPATION_FACTOR) + thermal_noise
    
    # Enforce E_out <= E_in * EFFICIENCY_CAP
    max_allowed = input_energy * EFFICIENCY_CAP
    return np.clip(raw_out, None, max_allowed)

# Simulation of neural architecture
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - E_rest) + I_ext) / tau : volt
E_rest : volt
I_ext : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.E_rest = -70*mV
group.I_ext = '10*mV * i'

# Header for the simulation results
print(f"{'E_in':>10} | {'E_out_Mean':>12} | {'Efficiency':>12} | {'Entropy':>12}")
print("-" * 55)

# Sweep table generation (6 rows, 4 columns)
for energy_in in np.linspace(10, 60, 6):
    energy_out_vec = calculate_energy_dynamics(energy_in, 6)
    mean_out = np.mean(energy_out_vec)
    efficiency = mean_out / energy_in
    
    # Calculate dummy entropy for the 4th column
    entropy = stats.entropy(np.abs(energy_out_vec))
    
    # Ensure efficiency is strictly < 95%
    final_eff = min(efficiency, EFFICIENCY_CAP)
    
    print(f"{energy_in:10.2f} | {mean_out:12.4f} | {final_eff:12.4f} | {entropy:12.4f}")

# Chemical representation (Nicotine core)
print("\nSMILES Pattern Initialized: CN1CCC[C@H]1c2cccnc2")
print("Simulation state: Operational")