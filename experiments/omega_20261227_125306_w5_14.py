import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

def simulate_neural_pharmacopoeia():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I = [0.1, 0.2, 0.15, 0.3, 0.25, 0.12] * volt
    
    M = SpikeMonitor(G)
    run(100*ms)
    return np.array(M.count) / 10.0

smiles_list = [
    "CN1CCC[C@H]1c2cccnc2",
    "CC1=CC(=O)CC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
    "COC(=O)C1C2CCC(C1OC(=O)c3ccccc3)N2C",
    "CC1=C(C(C(=C1)O)C)O",
    "CC(C)C1=CC=C(C=C1)O",
    "CN(C)CCC1=CNc2c1ccc(c2)O"
]

spikes = simulate_neural_pharmacopoeia()
logp_vals = [Descriptors.MolLogP(Chem.MolFromSmiles(s)) for s in smiles_list]

header = f"{'ID':<4} {'SMILES':<18} {'Spike_Rate':<12} {'LogP':<8} {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    s_rate = spikes[i]
    l_val = logp_vals[i]
    eff = round(min(0.93, (s_rate * 0.1) + (l_val * 0.05)), 2)
    print(f"{i+1:<4} {smiles_list[i][:15]+'...':<18} {s_rate:<12} {round(l_val, 2):<8} {eff:<10}")