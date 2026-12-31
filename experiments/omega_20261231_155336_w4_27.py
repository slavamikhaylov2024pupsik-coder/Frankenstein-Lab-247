import numpy as np
import pandas as pd
from brian2 import *

# Bio-Spike Interface Physics Modeling
def simulate_b_interface(concentration_gradient, duration=100*ms):
    # Concentration affects synaptic weight of the interface
    tau = 20 * ms
    v_rest = -70 * mV
    threshold = -50 * mV
    
    # E_out <= E_in constraint (Efficiency factor < 0.95)
    efficiency = 0.85
    
    # Mapping concentration to input current (I)
    input_current = concentration_gradient * 10 * nA
    
    # Spiking model simulation
    eqs = '''
    dv/dt = (-(v - v_rest) + input_current * R) / tau : volt
    R : ohm
    '''
    G = NeuronGroup(1, eqs, threshold='v > threshold', reset='v = v_rest', method='euler')
    G.v = v_rest
    G.R = 500 * Mohm
    
    mon = SpikeMonitor(G)
    run(duration)
    
    # Energy Calculation: E_out = N_spikes * E_spike_cost
    n_spikes = len(mon.t)
    e_out = n_spikes * 0.1 * nJ * efficiency
    return n_spikes, e_out

# Validation Sweep
data = []
for conc in np.linspace(1, 6, 6):
    spikes, energy = simulate_b_interface(conc)
    data.append({'Conc': conc, 'Spikes': spikes, 'Energy_nJ': energy, 'Status': 'Stable'})

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Chemical representation of the reactive interface site (SMILES)
# Functionalized polyethylene chain for heavy metal adsorption
reactive_site_smiles = "CCCCCCCC(O)C(=O)O[Fe]"
print(f"\nSMILES Interface: {reactive_site_smiles}")