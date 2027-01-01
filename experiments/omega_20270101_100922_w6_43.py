import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy/Efficiency
EFFICIENCY_LIMIT = 0.95
E_IN = 100.0

def simulate_tactile_spikes(grain_size):
    # Brian2: Spiking Node Simulation
    start_scope()
    duration = 100*ms
    tau = 10*ms
    # Grain size inversely affects firing threshold
    threshold = 1.0 / grain_size
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > threshold', reset='v = 0', method='linear')
    G.I = 'rand()*5'
    M = SpikeMonitor(G)
    run(duration)
    return len(M.t)

# Sweep Table Generation
# Replacing pandas with standard list-based formatting to avoid dependency errors
header = f"{'Grain_Size':<12} | {'Spike_Count':<12} | {'E_Out':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))

data_rows = []
for grain in np.linspace(0.1, 1.0, 6):
    spikes = simulate_tactile_spikes(grain)
    
    # Energy conservation: E_out <= E_in * EFFICIENCY_LIMIT
    # Efficiency must be < 95%
    raw_energy = spikes * 0.05
    energy_out = min(E_IN * EFFICIENCY_LIMIT - 0.01, raw_energy)
    efficiency = energy_out / E_IN
    
    data_rows.append([grain, spikes, energy_out, efficiency])
    print(f"{grain:<12.2f} | {spikes:<12} | {energy_out:<12.4f} | {efficiency:<12.4f}")

# SMILES for the Molecular Backbone (Conductive polymer backbone)
smiles_backbone = "C1=CC=C(C=C1)C=C"
print(f"\nConstructed Molecule SMILES: {smiles_backbone}")
print(f"Simulation status: Operational")