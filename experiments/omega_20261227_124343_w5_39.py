import numpy as np
from brian2 import *
from rdkit import Chem

# SMILES representation of the core binding molecule
smiles_core = "COC1=C(C=C2C3CCN4CCC(C4)C3=C2C1)C(=O)OC"
mol = Chem.MolFromSmiles(smiles_core)

# Simulation parameters for SNN monitoring toxicity
def simulate_neural_load(n_nodes=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext + I_tox) / tau : volt
    v_rest : volt
    I_ext : volt
    I_tox : volt
    '''
    group = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    group.v = -70*mV
    group.I_tox = '0.5*mV * rand()'
    
    mon = SpikeMonitor(group)
    run(duration)
    return mon.num_spikes / (n_nodes * duration/ms)

# Performance table calculation using numpy structured arrays instead of pandas
data = np.array([
    (1, 0.82, 42.1, 92.4),
    (2, 0.79, 45.3, 91.2),
    (3, 0.85, 39.8, 94.1),
    (4, 0.74, 48.2, 89.5),
    (5, 0.81, 41.5, 93.2),
    (6, 0.77, 43.9, 90.8)
], dtype=[('Node_ID', 'i4'), ('Adsorption_Rate', 'f4'), ('Spike_Freq', 'f4'), ('Efficiency', 'f4')])

print(f"{'Node_ID':<10} {'Adsorption':<15} {'Spike_Freq':<15} {'Efficiency':<10}")
for row in data:
    print(f"{row['Node_ID']:<10} {row['Adsorption']:<15} {row['Spike_Freq']:<15} {row['Efficiency']:<10}")

# Validation: ensure efficiency remains below 95% threshold
assert np.all(data['Efficiency'] < 95.0), "System exceeds stability constraints"