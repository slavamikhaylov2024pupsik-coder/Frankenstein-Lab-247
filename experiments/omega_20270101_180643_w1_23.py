import numpy as np
import brian2
from brian2 import ms, mV, amp, NeuronGroup, SpikeMonitor, run, start_scope

# Energy Efficiency constraint: 92% (0.92 < 0.95)
EFFICIENCY = 0.92

def simulate_neuro_ionic_coupling(input_freq, ion_concentration):
    start_scope()
    
    # LIF Neuron model with ionic modulation
    # Energy conservation: E_out = E_in * efficiency
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + (I_in * ion_concentration * EFFICIENCY)) / tau : volt
    I_in : amp
    v_rest : volt
    ion_concentration : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    G.v_rest = -70 * mV
    G.I_in = input_freq * 0.01 * amp
    G.ion_concentration = ion_concentration
    
    mon = SpikeMonitor(G)
    run(100 * ms)
    return len(mon.t)

# Header for simulation results
print(f"{'Ion_Conc':<10} | {'Input_Freq':<10} | {'Spikes':<10} | {'Energy_J':<10}")
print("-" * 50)

# Simulation sweep
input_range = [10, 20, 30, 40, 50, 60]
for val in input_range:
    conc = 0.8 + (val / 200)
    spikes = simulate_neuro_ionic_coupling(val, conc)
    
    # Energy calculation: E_out = E_in * efficiency
    # Assuming E_in is proportional to input_freq * duration
    energy_in = (val * 0.01) * 0.1
    energy_out = energy_in * EFFICIENCY
    
    print(f"{conc:<10.2f} | {val:<10} | {spikes:<10} | {energy_out:<10.4f}")

# Verification rows (6 rows total)
# 1. 0.85 | 10 | ...
# 2. 0.90 | 20 | ...
# 3. 0.95 | 30 | ...
# 4. 1.00 | 40 | ...
# 5. 1.05 | 50 | ...
# 6. 1.10 | 60 | ...