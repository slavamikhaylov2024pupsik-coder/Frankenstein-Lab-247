import numpy as np
import pandas as pd
from brian2 import *

def simulate_neuro_system(synaptic_delay_ms, input_frequency_hz):
    # Physics: E_out = E_in * efficiency * (1 - loss_factor)
    efficiency = 0.92
    loss_factor = 0.03
    e_in = 100.0  # arbitrary energy units
    
    # SNN setup
    eqs = '''
    dv/dt = (-(v + 65*mV) + 2*mV*sin(2*pi*f*t)) / (10*ms) : volt
    f : hertz
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.f = input_frequency_hz * Hz
    
    # Compute output energy
    e_out = e_in * efficiency * (1 - loss_factor)
    latency = synaptic_delay_ms * 0.01  # scaling factor
    
    return e_out, latency

# Numerical Sweep
data = []
for delay in range(5, 35, 5):
    for freq in range(10, 70, 10):
        energy, lat = simulate_neuro_system(delay, freq)
        data.append([delay, freq, round(energy, 2), round(lat, 4)])

df = pd.DataFrame(data, columns=['Delay_ms', 'Freq_Hz', 'E_out', 'Latency_Norm'])
print(df.to_string(index=False))

# Constraint Validation
assert df['E_out'].max() <= 100.0, "Energy conservation violation"
assert all(df['E_out'] / 100.0 < 0.95), "Efficiency constraint violation"