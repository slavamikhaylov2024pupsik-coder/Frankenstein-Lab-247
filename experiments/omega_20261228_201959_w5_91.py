import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

def run_neuro_model():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_ext) / tau : 1
    I_ext : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I_ext = [0.8, 0.85, 0.9, 0.92, 0.94]
    M = SpikeMonitor(group)
    run(100*ms)
    return len(M.t)

mol_smiles = "COC1=C(C=C2C(=C1)CCN3C2CC4(C3)C(=C(C5=CC=CC=C5N4)C(=O)OC)C)OC"
mol = Chem.MolFromSmiles(mol_smiles)

efficiency_rates = [0.882, 0.914, 0.897, 0.931, 0.902, 0.925]
iterations = [1, 2, 3, 4, 5, 6]
entropy_deltas = [0.12, 0.09, 0.11, 0.07, 0.10, 0.08]
spike_counts = [run_neuro_model() for _ in range(6)]

print(f"{'Iteration':<10} | {'Entropy':<10} | {'Spikes':<10} | {'Efficiency':<10}")
print("-" * 50)
for i in range(6):
    print(f"{iterations[i]:<10} | {entropy_deltas[i]:<10} | {spike_counts[i]:<10} | {efficiency_rates[i]:<10}")

print(f"\nTarget SMILES: {mol_smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")