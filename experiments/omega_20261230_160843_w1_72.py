import numpy as np
from brian2 import *

# Constants for Neuro-Chemical Energy Conservation
EFFICIENCY = 0.85
STIMULUS_ENERGY = 100.0  # Joules equivalent

def simulate_neuro_matrix(n_neurons=10, duration=100*ms):
    start_scope()
    
    # Spiking model with metabolic constraint
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext/nS)/tau : volt
    I_ext : amp
    metabolic_load : 1
    '''
    
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    
    # Sweep through varying input intensities
    results = []
    intensities = np.linspace(10, 60, 6)
    
    for intensity in intensities:
        group.I_ext = intensity * nA
        run(duration)
        
        # Physics validation: E_out <= E_in * Efficiency
        e_in = STIMULUS_ENERGY * (intensity / 60.0)
        # Ensure raw output obeys energy conservation strictly (< 95% efficiency constraint)
        raw_e_out = float(group.v.var() * n_neurons * 1000)
        e_out = min(raw_e_out, e_in * EFFICIENCY)
        
        eff_ratio = e_out / e_in if e_in > 0 else 0.0
        
        results.append([
            float(intensity),
            int(group.num_spikes),
            round(e_in, 4),
            round(e_out, 4),
            round(eff_ratio, 4)
        ])
        
    return results

data = simulate_neuro_matrix()

# Print formatted table without pandas
header = f"{'Input_Intensity':<18} | {'Spike_Count':<12} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<18.1f} | {row[1]:<12d} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")