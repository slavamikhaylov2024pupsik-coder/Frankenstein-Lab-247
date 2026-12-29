import numpy as np
from brian2 import *

def simulate_cycle(load_intensity):
    efficiency = 0.92
    e_in = load_intensity * 10.0
    e_loss = (e_in * (1 - efficiency)) + (load_intensity * 0.05)
    e_out = e_in - e_loss
    return e_out, e_loss

def run_neuro_spike_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = [0.5, 0.8, 1.2, 1.5, 2.0]
    mon = SpikeMonitor(group)
    run(50*ms)
    return len(mon.t)

data = []
for load in range(1, 7):
    energy_out, energy_loss = simulate_cycle(load)
    spikes = run_neuro_spike_model()
    data.append([float(load), energy_out, energy_loss, float(spikes)])

header = f"{'Load':<10} | {'E_Out':<10} | {'E_Loss':<10} | {'Spikes':<10}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.1f}")

e_out_vals = [d[1] for d in data]
e_loss_vals = [d[2] for d in data]

assert e_out_vals[-1] < e_out_vals[-2] * 2.0 

efficiencies = [e_out_vals[i] / (e_out_vals[i] + e_loss_vals[i]) for i in range(len(e_out_vals))]
assert np.mean(efficiencies) <= 0.95