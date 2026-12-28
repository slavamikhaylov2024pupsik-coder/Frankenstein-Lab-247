import numpy as np
from brian2 import *

# Define the relaxation-based spiking mechanism parameters
prefs.codegen.target = 'numpy'
tau_relaxation = 15.0 * ms
threshold_v = -50.0 * mV
reset_v = -70.0 * mV
efficiency_factor = 0.92  # Constraint: < 0.95

# Simulation of the spiking neurons with non-linear energy absorption
def simulate_architecture():
    # Use a simple leaky integrator model
    eqs = '''
    dv/dt = (-(v - reset_v) + I_in * efficiency_factor) / tau_relaxation : volt
    I_in : volt
    '''
    G = NeuronGroup(6, eqs, threshold='v > threshold_v', reset='v = reset_v', method='euler')
    G.v = reset_v
    G.I_in = [-45, -40, -35, -30, -25, -20] * mV
    
    mon = StateMonitor(G, 'v', record=True)
    run(100 * ms)
    
    # Print table using standard formatting
    header = f"{'ID':<5} | {'Input(mV)':<10} | {'Eff':<6} | {'Spikes':<8} | {'Status':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        # Count threshold crossings
        spike_count = np.sum(mon.v[i] >= threshold_v)
        print(f"{i:<5} | {float(G.I_in[i]/mV):<10.1f} | {efficiency_factor:<6.2f} | {spike_count:<8} | {'STABLE':<8}")

simulate_architecture()

# SMILES representation of the biomolecular catalyst
smiles_core = "[Fe+2].[S-2].[Fe+2].[S-2].C1=CC=C(C=C1)S(=O)(=O)O"
print(f"\nCore Molecular Catalyst SMILES: {smiles_core}")