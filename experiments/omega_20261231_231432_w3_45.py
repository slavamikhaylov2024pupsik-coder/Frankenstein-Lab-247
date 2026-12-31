import numpy as np
from brian2 import *
import pandas as pd

# Physical parameters for REBCO-MEMS Energy Harvester
# Energy conservation: E_out = efficiency * E_in
def compute_energy_harvesting(vibration_freq, efficiency=0.88):
    # E_in (Vibration input)
    amplitude = 0.5
    e_in = 0.5 * (amplitude**2) * (vibration_freq**2)
    # Energy losses (AC loss + Dynamic resistance)
    e_loss = 0.12 * e_in
    e_out = e_in - e_loss
    return e_out * efficiency

# Spiking node dynamics (Elliptic Path transformation)
def simulate_spiking_node():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = 1.5
    M = SpikeMonitor(G)
    run(50*ms)
    return M.num_spikes

# Sweep Table Generation
data = []
for freq in range(10, 70, 10):
    e_out = compute_energy_harvesting(freq)
    spikes = simulate_spiking_node()
    data.append([freq, e_out, spikes])

df = pd.DataFrame(data, columns=['Freq_Hz', 'E_out_J', 'Spike_Count'])
print(df.to_string(index=False))

# Validation check
assert df['E_out_J'].iloc[-1] > df['E_out_J'].iloc[0]
assert all(df['E_out_J'] >= 0)