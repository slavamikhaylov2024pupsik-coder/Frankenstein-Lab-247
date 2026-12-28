import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def get_mol_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return 0.0, 0.0
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_neural_response(stress_factor):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext) / tau : 1
    v_rest : 1
    I_ext : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v_rest = 0.1
    G.I_ext = abs(stress_factor) * 0.5
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

smiles_list = ["CCO", "c1ccccc1", "CCN(CC)CC", "C1CCCCC1", "CC(=O)O", "c1cc(ccc1O)O"]
print(f"{'SMILES':<12} | {'MW':<8} | {'LogP':<8} | {'Spikes':<8} | {'Efficiency'}")
print("-" * 65)

for s in smiles_list:
    mw, logp = get_mol_properties(s)
    spikes = simulate_neural_response(logp)
    efficiency = 0.94 - (0.001 * (mw/10))
    print(f"{s:<12} | {mw:<8.1f} | {logp:<8.2f} | {spikes:<8} | {efficiency:.4f}")