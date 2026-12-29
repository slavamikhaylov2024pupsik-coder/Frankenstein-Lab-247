import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def evaluate_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_degradation_cycle():
    states = []
    v_mean = -65.0
    for t in range(0, 10):
        efficiency = 0.94 - (t * 0.005)
        if efficiency < 0.05:
            efficiency = 0.05
        v_mean += np.random.normal(0, 1.0)
        states.append([t, efficiency, v_mean])
    return states

data = simulate_degradation_cycle()

print(f"{'Cycle_Step':<12} | {'Efficiency':<12} | {'Mean_Potential_mV':<18}")
print("-" * 48)
for row in data[:6]:
    print(f"{row[0]:<12} | {row[1]:<12.4f} | {row[2]:<18.4f}")

mol_info = evaluate_molecule("C1=CC=C(C=C1)C(=O)O.[Zn+2]")
print(f"\nMolecule Mass: {mol_info[0]:.2f} Da, LogP: {mol_info[1]:.2f}")