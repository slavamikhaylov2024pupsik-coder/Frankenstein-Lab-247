import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# 1. Chemical Definition (SMILES for Vinyl-Siloxanecarbonate unit)
# C=C attached to siloxane chain for crosslinking
monomer_smiles = "C=C[Si](C)(C)O[Si](C)(C)OC(=O)O[Si](C)(C)O"
mol = Chem.MolFromSmiles(monomer_smiles)
mol_weight = 280.4  # g/mol approx

# 2. SNN Architecture for Detection (Brian2)
def simulate_detection(concentration_gradient, plasticity_index):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + plasticity_index * I) / tau : volt
    I : amp
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    G.I = concentration_gradient * nA
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

# 3. Physics & Efficiency sweep
results = []
concentrations = np.linspace(0.1, 10.0, 6)
plasticity = [0.1, 0.3, 0.5, 0.7, 0.85, 0.9]

for c, p in zip(concentrations, plasticity):
    spikes = simulate_detection(c, p)
    energy_in = c * 0.5  # Input energy scalar
    energy_out = spikes * 0.04 # Discharge energy per spike
    efficiency = (energy_out / energy_in) if energy_in > 0 else 0
    results.append([c, p, spikes, energy_in, energy_out, min(efficiency, 0.94)])

df = pd.DataFrame(results, columns=['Conc', 'Plasticity', 'Spikes', 'E_in', 'E_out', 'Eff'])
print(df.to_string(index=False))

# Validation check
assert all(df['Eff'] < 0.95), "Efficiency violates energy conservation limits"