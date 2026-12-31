import numpy as np
import pandas as pd
from brian2 import *

# Constants for electrochemical spike threshold
THRESHOLD_V = 0.05 * volt
TAU = 10 * ms

def simulate_sensing_node(concentration_factor):
    """
    Simulation of spiking node response to PFAS-microplastic adsorption event.
    Energy conservation: E_out = E_in * efficiency (0.85)
    """
    start_scope()
    efficiency = 0.85
    duration = 100 * ms
    
    # Neuron model: Leaky Integrate-and-Fire
    eqs = '''
    dv/dt = (-(v + 0.01*volt) + concentration_factor * 0.1*volt) / TAU : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > THRESHOLD_V', reset='v = 0*volt', method='euler')
    M = SpikeMonitor(G)
    run(duration)
    
    spike_count = len(M.t)
    power_out = spike_count * 0.01 * efficiency
    return spike_count, power_out

# Sweep table validation
results = []
for c in np.linspace(0.1, 1.0, 6):
    spikes, power = simulate_sensing_node(c)
    results.append({'Conc_Ratio': round(c, 2), 'Spike_Rate_Hz': spikes * 10, 'Energy_Output_uJ': round(power, 4)})

df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))

# SMILES representation of the sensing interface: UV-aged polystyrene derivative
# C(C1=CC=CC=C1)C (Polystyrene base) with functionalized thiol-site
smiles_interface = "SC1=CC=C(C=C1)CC(C)C"
print(f"\nTarget Molecule SMILES: {smiles_interface}")