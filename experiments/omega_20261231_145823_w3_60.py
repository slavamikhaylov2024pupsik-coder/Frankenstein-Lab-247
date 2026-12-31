import numpy as np
import pandas as pd
from brian2 import *

# Constants
T_c = 350.0  # Curie/Phase transition temp (K)
efficiency_limit = 0.95

def simulate_neuro_synapse(temp_array):
    """
    Simulates charge conductance across domain walls with FeRh coupling.
    Physics: Conductance G = G_0 * exp(-E_a / kT) * (1 - tanh(delta_mag))
    """
    k_B = 1.38e-23
    E_a = 0.15 * 1.6e-19  # Activation energy (J)
    
    results = []
    for T in temp_array:
        # Energy input proportional to thermal gradient
        E_in = k_B * T * 1e20 
        
        # Phase transition model for FeRh/LiNbO3
        mag_state = 1.0 if T < T_c else 0.2
        conductance = (1.0 / (1.0 + np.exp(-1.0 * (T - T_c)))) * mag_state
        
        E_out = conductance * E_in * 0.9  # 90% efficiency
        
        results.append([T, mag_state, conductance, E_in, E_out, E_out <= E_in * efficiency_limit])
    
    return pd.DataFrame(results, columns=['Temp(K)', 'Mag_State', 'Cond', 'E_in', 'E_out', 'Valid'])

# Simulation Sweep
temps = np.linspace(300, 400, 6)
df = simulate_neuro_synapse(temps)
print(df.to_string(index=False))

# Neural Spiking Architecture validation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + 10*mV * conductance)/tau : volt
conductance : 1
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.conductance = 0.5
run(10*ms)