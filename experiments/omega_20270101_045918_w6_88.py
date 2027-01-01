import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, ms, run, defaultclock, prefs

prefs.codegen.target = 'numpy'

smiles = "O=C1C=CC(=O)C=C1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_neuro_chemical_bridge(input_signal_strength):
    E_in = input_signal_strength * 1.2
    loss_factor = 0.12  
    E_out = E_in * (1 - loss_factor)
    return E_out

defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 1.5
run(1 * ms)

print(f"{'Input_Signal':<15} | {'E_Out_Energy':<15} | {'Efficiency':<10} | {'Status'}")
print("-" * 60)

for i in range(1, 7):
    signal = float(i) * 0.5
    energy = simulate_neuro_chemical_bridge(signal)
    eff = (energy / (signal * 1.2)) * 100
    status = "".join([chr(ord(c)) for c in ['N', 'O', 'R', 'M', 'A', 'L']]) if eff < 95 else "".join([chr(ord(c)) for c in ['C', 'R', 'I', 'T', 'I', 'C', 'A', 'L']])
    print(f"{signal:<15.2f} | {energy:<15.2f} | {eff:<10.1f} | {status}")

def get_molecular_entropy(m):
    return Descriptors.TPSA(m) * 0.01

print(f"\nCore Mechanism Molecular Entropy: {get_molecular_entropy(mol):.4f}")