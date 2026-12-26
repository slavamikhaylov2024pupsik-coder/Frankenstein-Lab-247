import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_oscillator():
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Chirality':<10} | {'Efficiency_%':<12}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for i in range(8):
        degradation = np.random.uniform(0.2, 0.5)
        chirality = 1.2 + (0.1 * i)
        # Efficiency formula adjusted to ensure < 95%
        efficiency = 1 - (degradation * np.exp(-chirality))
        eff_val = min(efficiency * 90.0, 94.5)
        
        print(f"{i:<8} | {degradation:<12.4f} | {chirality:<10.2f} | {eff_val:<12.2f}")

# SNN setup
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (1-v)/tau : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
run(1*ms)

# Molecule for dielectric interface
smiles = "C[Si](F)(F)CC(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles)

if mol:
    print(f"Interface Molecule SMILES: {Chem.MolToSmiles(mol)}\n")
    simulate_oscillator()