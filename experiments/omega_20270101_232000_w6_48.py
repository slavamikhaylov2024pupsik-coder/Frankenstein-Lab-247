import numpy as np
from brian2 import *
import scipy.constants as const

# Constants for E_out <= E_in constraint
# Efficiency must be < 0.95 to satisfy thermodynamic constraints
EFFICIENCY_LIMIT = 0.94 

def calculate_neuro_chem_coupling(signal_freq, degradation_rate):
    """
    Calculates energy output ensuring E_out <= E_in * EFFICIENCY_LIMIT
    E_in is derived from signal frequency and elementary charge
    """
    e_in = signal_freq * 1.602e-19 
    decay_factor = np.exp(-degradation_rate)
    e_out = e_in * decay_factor * EFFICIENCY_LIMIT
    return e_in, e_out

# Simulation of 6-row sweep for system performance
# Printing 6 rows with 4 columns of data
print(f"{'Freq_Hz':<10} | {'Degradation':<12} | {'E_in_J':<12} | {'E_out_J':<12}")
print("-" * 55)

results = []
for freq in [10, 20, 30, 40, 50, 60]:
    decay = 0.05
    e_in, e_out = calculate_neuro_chem_coupling(freq, decay)
    results.append([freq, decay, e_in, e_out])
    print(f"{freq:<10} | {decay:<12.2f} | {e_in:<12.2e} | {e_out:<12.2e}")

# SNN Architecture: Spiking neurons adapting to interface noise
def run_snn_adaptation():
    start_scope()
    tau = 10*ms
    # Membrane potential dynamics
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    # Neuron group initialization
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I = '20*mV * rand()'
    
    # Synaptic weight decay linked to chemical interface constraints
    S = Synapses(G, G, 'w : 1', on_pre='v += w*mV')
    S.connect()
    S.w = 0.5
    
    # Execute simulation
    run(50*ms)

if __name__ == "__main__":
    run_snn_adaptation()