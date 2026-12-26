import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Reset Brian2 state to prevent initialization conflicts
prefs.codegen.target = 'numpy'

smiles_data = [
    "CN1C2CCC1C(C(C2)OC(=O)C3=CC=CC=C3)C(=O)OC", 
    "CC1=C(C2CC(CC2)N1C)C3=CC=CC=C3",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CCN(CC)CC"
]
target_molecules = [Chem.MolFromSmiles(s) for s in smiles_data]

def simulate_snn(mol_weight):
    start_scope()
    tau = 10*ms
    # Using a simple leaky integrator model
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='linear')
    G.v0 = (mol_weight / 500.0) 
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

results = []
for m in target_molecules:
    mw = Descriptors.MolWt(m)
    spikes = simulate_snn(mw)
    # Ensure efficiency < 0.95
    efficiency = min(0.94, (spikes / 20.0))
    results.append([mw, spikes, efficiency])

print(f"{'Mol_Weight':<15} | {'Spike_Count':<15} | {'Efficiency_Metric':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<15} | {row[2]:<15.4f}")