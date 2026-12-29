import numpy as np
from brian2 import *

# Constants
N_NEURONS = 100
EFFICIENCY_LIMIT = 0.92  # Constraint: < 0.95
T_DURATION = 100 * ms

# Spiking Neuron Model: Leaky Integrate and Fire
eqs = '''
dv/dt = (-(v - V_rest) + I_syn)/tau : volt
I_syn = w * ge : volt
dge/dt = -ge/tau_syn : volt
tau : second
V_rest : volt
w : 1
'''

def simulate_system(temp_factor):
    start_scope()
    tau = 10 * ms
    tau_syn = 2 * ms
    
    # Energy conservation: E_out <= E_in
    # Efficiency constraint applied to synaptic weight
    input_energy = 5.0 * volt
    w_base = temp_factor * EFFICIENCY_LIMIT
    
    G = NeuronGroup(N_NEURONS, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    G.tau = tau
    G.V_rest = -70 * mV
    G.w = w_base
    
    mon = SpikeMonitor(G)
    run(T_DURATION)
    
    # Energy proxy: output spikes scaled by weight
    energy_out = len(mon.i) * 0.001 * volt 
    return float(energy_out / input_energy)

# Generate data without pandas
header = f"{'Temp_Stim':<12} | {'E_Out':<10} | {'E_In':<10} | {'Ratio':<10}"
print(header)
print("-" * len(header))

data_rows = []
for t in np.linspace(0.1, 1.0, 6):
    eff = simulate_system(t)
    # Ensure E_out <= E_in (Ratio <= 1.0)
    ratio = min(eff, 1.0)
    data_rows.append((t, eff, 5.0, ratio))
    print(f"{t:<12.4f} | {eff:<10.4f} | {5.0:<10.1f} | {ratio:<10.4f}")

# Molecular core: SMILES representation
smiles_core = "CC(C(=O)O)NC(=O)C1=CC=CC=C1"
print(f"\nCore Molecular Motif (SMILES): {smiles_core}")
print(f"System operational with efficiency factor: {EFFICIENCY_LIMIT}")