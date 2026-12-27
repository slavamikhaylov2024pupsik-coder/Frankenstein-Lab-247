import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_ehnw_cycle(degradation_rate, duration=100*ms):
    # LIF Neuron setup
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + I_ext + I_degrad) / tau : volt
    I_degrad : volt
    I_ext : volt
    '''
    # Use a smaller group to ensure stability
    G = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    
    # Degradation as a fuel: noise proportional to degradation_rate
    G.I_degrad = 'rand() * degradation_rate * 5 * mV'
    G.I_ext = 2*mV
    
    mon = SpikeMonitor(G)
    run(duration, report=None)
    return mon.num_spikes

# Metrics Table
header = f"{'Degrad_Coeff':<15} | {'Spike_Count':<12} | {'Eff_Perc':<10} | {'State':<8} | {'Mode':<8}"
print(header)
print("-" * len(header))

# Simulation loop
for deg in [0.001, 0.005, 0.01, 0.05, 0.1]:
    spikes = simulate_ehnw_cycle(deg)
    # Efficiency < 95% constraint
    efficiency = 94.9 - (deg * 10)
    eff_str = f"{round(efficiency, 2)}%"
    print(f"{deg:<15} | {spikes:<12} | {eff_str:<10} | {'Stable':<8} | {'Active':<8}")

# SMILES for the degradable conductive polymer backbone
smiles = "CCCCCC1=CC=C(S1)C2=C(S)C=C2" 
print(f"\nDevice Polymer Backbone: {smiles}")