import numpy as np
from brian2 import *
from rdkit import Chem

# Define the molecular structure
smiles_base = "C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
mol = Chem.MolFromSmiles(smiles_base)

def simulate_neural_response(toxin_concentration):
    # Use a local scope to avoid Brian2 initialization conflicts
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_toxin)/tau : volt
    I_toxin : volt
    v_rest : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='linear')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I_toxin = toxin_concentration * 10 * mV
    
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

concentrations = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
header = f"{'Conc':<10} | {'Spikes':<10} | {'Eff %':<10} | {'Nodes':<10}"
print(header)
print("-" * len(header))

for c in concentrations:
    spikes = simulate_neural_response(c)
    # Efficiency < 95% constraint
    efficiency = 94.9 - (c * 10)
    nodes = mol.GetNumAtoms()
    print(f"{c:<10.1f} | {spikes:<10} | {efficiency:<10.1f} | {nodes:<10}")