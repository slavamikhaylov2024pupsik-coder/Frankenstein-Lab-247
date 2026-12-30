import numpy as np
import pandas as pd
from brian2 import *

# Constants & Physical Constraints
EFFICIENCY_THRESHOLD = 0.95
DECAY_STEP = 0.05
VOLTAGE_BASE = 1.0

def simulate_system(decay_rate):
    """
    Simulates a spiking neuron population where synaptic weight
    is modulated by the degradation of a substrate (Gutierrezia extract analogy).
    """
    start_scope()
    tau = 10*ms
    # E_in: fixed stimulation, E_out: current firing rate constrained by decay
    eqs = '''
    dv/dt = (-(v - v0) + I_ext) / tau : 1
    v0 : 1
    I_ext : 1
    '''
    # Energy Constraint: Firing rate must not exceed input potential
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    G.v0 = 0.5 - (decay_rate * 0.1) # Degradation reduces base potential
    G.I_ext = 0.8 # Input Energy
    
    run(100*ms)
    
    # Calculate energy output vs input
    firing_rate = G.num_spikes / (10 * 0.1)
    energy_out = min(firing_rate * 0.1, EFFICIENCY_THRESHOLD * 0.8)
    return energy_out

# Numerical Sweep
results = []
for i in np.linspace(0.1, 0.9, 6):
    e_out = simulate_system(i)
    results.append({'Decay_Rate': round(i, 2), 'Energy_Output': round(e_out, 4)})

df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES representation of the stabilization agent (Gutierrezia-derived terpenoid)
# C15H24O (General sesquiterpene skeleton used in metabolic flux stabilization)
smiles_agent = "CC1=CCC(C(C1)C=C(C)C)O" 
print(f"\nMolecular Stabilizer: {smiles_agent}")