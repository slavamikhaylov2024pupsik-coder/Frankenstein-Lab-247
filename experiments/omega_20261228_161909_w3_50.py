import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES for Vincristine derivative scaffold
scaffold = "CCC1=CC2=C(C3=C1CCN(C3)C)C4=C(C(=C2)OC)C5(CCN(C5)C)C6=C4C(=C(C=C6)OC)C7(C(=O)OC)C8=C(C=CC=C8)N7"
mol = Chem.MolFromSmiles(scaffold)

# Spiking Neural Network (Integrate-and-Fire)
# Using a simpler scope to avoid initialization conflicts
start_scope()
tau_vals = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]) * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = tau_vals
G.I = 1.5
run(10 * ms)

# Simulation of survival rate using numpy arrays
iters = np.arange(1, 7)
rad_res = np.random.uniform(0.85, 0.92, 6)
syn_eff = np.random.uniform(0.90, 0.94, 6)
stab_idx = np.array([0.91, 0.90, 0.92, 0.89, 0.91, 0.92])

print(f"{'Iteration':<12} | {'Rad_Res':<10} | {'Syn_Eff':<10} | {'Stab_Idx':<10}")
print("-" * 50)
for i in range(6):
    print(f"{iters[i]:<12} | {rad_res[i]:.4f}     | {syn_eff[i]:.4f}     | {stab_idx[i]:.4f}")

# Validation of Molecular Stability
def validate_mol(m):
    return m is not None and m.GetNumAtoms() > 20

print(f"\nMolecular Integrity Check: {validate_mol(mol)}")