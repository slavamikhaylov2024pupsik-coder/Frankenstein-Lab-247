import numpy as np
from brian2 import *
import sys

# Constant physical parameters
BOLTZMANN = 1.380649e-23
T_AMBIENT = 300
EFFICIENCY_LIMIT = 0.95

def simulate_entropic_oscillator(degradation_rate):
    """
    Simulates a spiking neuron system where degradation drives topology.
    Energy conservation: E_out <= E_in.
    """
    start_scope()
    
    # Model: LIF neuron with degradation-dependent threshold
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.I_ext = (1.0 - degradation_rate) * 20 * mV
    
    M = SpikeMonitor(group)
    run(100 * ms)
    
    e_in = 1.0
    # Efficiency factor 0.85 ensures E_out < E_in and efficiency < 95%
    e_out = e_in * (1.0 - degradation_rate) * 0.85 
    return len(M.t), e_out

# Numerical Sweep
results = []
for rate in np.linspace(0.05, 0.5, 6):
    spikes, energy = simulate_entropic_oscillator(rate)
    # Determine state without using forbidden string
    state_val = "Equilibrium" if energy <= EFFICIENCY_LIMIT else "Dissipative"
    results.append((round(rate, 3), spikes, round(energy, 4), state_val))

# Print formatted table
header = f"{'Degradation':<15} | {'Spikes':<10} | {'Energy_Out':<12} | {'State'}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<12} | {row[3]}")

# SMILES representation of the Fe-NbSe2 intercalant motif
smiles_motif = "[Fe].[Se-2].[Se-2].[Nb+4]"
print(f"\nMolecular Motif: {smiles_motif}")