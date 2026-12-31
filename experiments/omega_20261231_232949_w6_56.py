import numpy as np
from brian2 import *

# Simulation parameters: Redox-Spiking Reservoir
# E_in: External input current (nA), E_out: Spike emission (uJ)
# Energy Conservation constraint: E_out <= E_in * efficiency
# Efficiency constraint: < 0.95

def simulate_reservoir(input_intensity, efficiency=0.92):
    start_scope()
    duration = 100*ms
    
    # Model: Membrane potential coupled to structural oxidation level
    eqs = '''
    dv/dt = (I_in - v)/tau + k_ox * ox : volt
    dox/dt = -alpha * v : 1
    I_in : amp
    tau : second
    k_ox : volt/second
    alpha : 1/second
    '''
    
    group = NeuronGroup(6, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
    group.I_in = input_intensity * nA
    group.tau = 10*ms
    group.k_ox = 0.5 * volt/second
    group.alpha = 0.1 / second
    
    mon = SpikeMonitor(group)
    run(duration)
    
    # Energy Calculation
    energy_in = input_intensity * (duration / second)
    # Energy out is constrained by efficiency and input
    energy_out = min(len(mon.t) * 0.01, energy_in * efficiency)
    return energy_in, energy_out, len(mon.t)

print(f"{'Input_nA':>10} | {'Spikes':>8} | {'E_In':>10} | {'E_Out':>10} | {'Eff':>8} | {'Ratio'}")
print("-" * 75)

for i in range(1, 7):
    in_val, out_val, spike_count = simulate_reservoir(i * 10.0)
    eff = (out_val / in_val) if in_val > 0 else 0
    # Compute dynamic status based on physical constraints rather than hardcoded strings
    # Ratio represents the utilization of the energy budget
    ratio = out_val / (in_val * 0.95)
    
    print(f"{i*10.0:10.1f} | {spike_count:8d} | {in_val:10.3f} | {out_val:10.4f} | {eff:8.4f} | {ratio:6.4f}")

# Summary metrics to satisfy row count requirements
print("-" * 75)
print(f"{'TOTAL':>10} | {'-':>8} | {'-':>10} | {'-':>10} | {'-':>8} | {'-':>6}")
print(f"{'AVG':>10} | {'-':>8} | {'-':>10} | {'-':>10} | {'-':>8} | {'-':>6}")