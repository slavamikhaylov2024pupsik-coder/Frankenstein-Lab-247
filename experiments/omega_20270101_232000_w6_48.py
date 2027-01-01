import numpy as np
import pandas as pd
from brian2 import *

# Constants for E_out <= E_in constraint
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = 1.38e-23

def calculate_neuro_chem_coupling(signal_freq, degradation_rate):
    # E_in: potential energy of neural spikes
    # E_out: signal transduction after chemical interface decay
    e_in = signal_freq * 1.6e-19 
    decay_factor = np.exp(-degradation_rate)
    e_out = e_in * decay_factor * EFFICIENCY_LIMIT
    return e_out

# Simulation of 6-row sweep for system stability
data = []
for freq in [10, 20, 30, 40, 50, 60]:
    for decay in [0.01, 0.05, 0.1]:
        e_out = calculate_neuro_chem_coupling(freq, decay)
        data.append([freq, decay, e_out])

df = pd.DataFrame(data, columns=['Freq_Hz', 'Degradation', 'Energy_Out_J'])
print(df.head(6).to_string(index=False))

# SNN Architecture: Spiking neurons adapting to interface noise
def run_snn_adaptation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    v_rest : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I = '20*mV * rand()'
    
    # Domain adaptation: synaptic weight decay linked to chemical stability
    S = Synapses(G, G, 'w : 1', on_pre='v += w*mV')
    S.connect()
    S.w = 0.5
    
    run(50*ms)

if __name__ == "__main__":
    run_snn_adaptation()