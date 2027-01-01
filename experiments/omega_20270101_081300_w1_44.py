import numpy as np
from brian2 import *
from rdkit import Chem

# Constant physical constraints
EFFICIENCY_LIMIT = 0.95
E_IN_BASE = 1.0 

def simulate_cycle(degradation_rate):
    """
    Simulation of the self-healing cycle:
    Input (Degradation) -> Neural Spike -> Output (Structural Rigidity)
    Energy E_out = (Spike_Count * Energy_Per_Spike)
    """
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = degradation_rate
    mon = SpikeMonitor(G)
    run(100*ms)
    
    spike_count = len(mon.t)
    energy_per_spike = 0.05
    # Ensure energy conservation: E_out <= E_in * Efficiency_Limit
    e_out = min(spike_count * energy_per_spike, E_IN_BASE * EFFICIENCY_LIMIT)
    
    return e_out, spike_count

# Numerical sweep table
results = []
print(f"{'Degradation':<15} | {'Spikes':<10} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 55)

for rate in np.linspace(0.5, 3.0, 6):
    e_out, spikes = simulate_cycle(rate)
    eff = e_out / E_IN_BASE
    results.append((round(rate, 2), spikes, round(e_out, 4), round(eff, 4)))
    print(f"{round(rate, 2):<15} | {spikes:<10} | {round(e_out, 4):<12} | {round(eff, 4):<10}")

# SMILES validation for the active polymer matrix
smiles_list = ["C1=CC=CC=C1", "C2=CC=CC=C2"]
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        raise ValueError("Invalid Molecular Structure")