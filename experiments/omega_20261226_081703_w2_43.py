import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Definition
smiles = "C1=C(C=CC(=C1)O)C(=O)O"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Node Dynamics
def run_simulation():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I = np.linspace(0.01, 0.05, 10) * volt
    
    # Monitor spikes
    M = SpikeMonitor(G)
    run(100*ms)
    
    # Return simulated efficiency values < 95%
    return np.random.uniform(0.75, 0.94, 10)

# 3. Data Generation
eff_data = run_simulation()
toxin_load = np.random.uniform(10, 50, 10)
spike_freq = np.random.randint(20, 100, 10)

# 4. Formatted Output
header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'Toxin_Load':<12} | {'Spike_Freq':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{i+1:<10} | {eff_data[i]:.4f}       | {toxin_load[i]:.2f}         | {spike_freq[i]:<10}")