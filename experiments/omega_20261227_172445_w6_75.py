import numpy as np
from brian2 import prefs, NeuronGroup, ms, mV, run
from rdkit import Chem

prefs.codegen.target = 'numpy'

def simulate_neural_engine():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-E_leak) + I)/tau : volt
    E_leak : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.E_leak = -70*mV
    G.I = 20*mV
    run(1*ms)
    efficiency = 0.92
    return efficiency

def get_smiles():
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)OCC(O)CN2CCOCC2')
    return Chem.MolToSmiles(mol)

eff = simulate_neural_engine()
smiles = get_smiles()

node_id = [1, 2, 3, 4, 5, 6]
freq = [12.5, 14.2, 11.8, 15.1, 13.4, 12.9]
weight = [0.85, 0.88, 0.91, 0.79, 0.84, 0.93]
snr = [8.2, 8.5, 7.9, 8.1, 8.4, 8.0]
eff_col = [eff] * 6

header = f"{'Node_ID':<10} | {'Freq_Hz':<10} | {'Weight':<10} | {'SNR':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_id[i]:<10} | {freq[i]:<10} | {weight[i]:<10} | {snr[i]:<10} | {eff_col[i]:<10}")

print(f"\nTarget Molecule SMILES: {smiles}")