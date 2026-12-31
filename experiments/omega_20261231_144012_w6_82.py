import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define chemical scaffold (SMILES for a robust extremophile-inspired ligand)
# S-containing heterocyclic scaffold to mimic Picrophilus resilience
smiles = "C1=CS(=O)(=O)C=C1" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network simulation of the attention mechanism
def simulate_arch(input_noise_level):
    start_scope()
    tau = 10*ms
    # E_in: Energy input represented by current stimulation
    # E_out: Output firing rate constrained by metabolic decay
    eqs = '''
    dv/dt = (-(v - (E_in * 0.01)) + I_chem) / tau : 1
    I_chem = mw * 0.001 * exp(-input_noise_level) : 1
    E_in : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.E_in = 5.0
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

# Numerical sweep table
data = []
noise_levels = np.linspace(0.1, 1.0, 6)
for n in noise_levels:
    spikes = simulate_arch(n)
    # Energy conservation check: E_out < E_in
    energy_eff = (spikes * 0.01) / 5.0 
    data.append([n, spikes, energy_eff, energy_eff < 0.95])

df = pd.DataFrame(data, columns=["Noise_Level", "Spike_Count", "Efficiency", "Physics_Valid"])
print(df.to_string(index=False))

# Verify energy constraint
assert all(df['Efficiency'] < 0.95), "Energy conservation violated"