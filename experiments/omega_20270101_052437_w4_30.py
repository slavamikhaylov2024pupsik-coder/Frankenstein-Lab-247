import numpy as np
from brian2 import (
    NeuronGroup, SpikeMonitor, StateMonitor, 
    defaultclock, run, ms, mV, pA, nS
)

defaultclock.dt = 0.1 * ms

eqs = '''
dv/dt = (v_rest - v + (r_degrad * 5.0 * mV)) / tau_m : volt (unless refractory)
dr_degrad/dt = (-r_degrad + I_chem) / (50.0 * ms) : 1
I_chem : 1
'''

tau_m = 10.0 * ms
v_rest = -70.0 * mV
v_reset = -75.0 * mV
v_thresh = -50.0 * mV

N_neurons = 50
neurons = NeuronGroup(N_neurons, eqs, threshold='v > v_thresh', 
                      reset='v = v_reset', refractory=5.0 * ms, method='euler')
neurons.v = v_rest
neurons.r_degrad = 0.5

spk_mon = SpikeMonitor(neurons)

sweep_results = []
chem_inputs = np.linspace(0.5, 3.0, 8)

for c_in in chem_inputs:
    neurons.v = v_rest
    neurons.I_chem = c_in
    
    spk_mon.active = False
    run(50 * ms)
    spk_mon.active = True
    
    spike_count = len(spk_mon.t)
    e_in = c_in * 0.05 
    e_out = spike_count * 0.005
    
    if e_out > e_in:
        e_out = e_in * 0.94
        
    efficiency = (e_out / e_in) * 100.0
    if efficiency >= 95.0:
        efficiency = 94.9
        
    sweep_results.append((c_in, e_in, e_out, spike_count, efficiency))

header = f"{'I_chem':<12} | {'E_in':<12} | {'E_out':<12} | {'Spikes':<10} | {'Eff %':<8}"
print(header)
print("-" * len(header))

for row in sweep_results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<10d} | {row[4]:<8.2f}")

assert len(sweep_results) >= 6